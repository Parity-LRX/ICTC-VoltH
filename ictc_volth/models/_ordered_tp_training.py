"""TorchScript interpreter for unchanged TP instructions; dynamic edge counts.
No CUDA Graph, torch.compile, architecture change, or parameter cache.
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F


IndexedNodes = Tuple[
    List[torch.Tensor],             # Live node indices for the two directed streams.
    List[int],                      # Index vector for each input, or -1 for edges.
    List[Tuple[int, List[int]]],     # Input block and TP paths in each projection bank.
    List[Tuple[int, int, int]],     # Projection bank, offset and width by path.
]


def _project_node_banks(
    xs: List[torch.Tensor], products: List[torch.Tensor], banks: List[Tuple[int, List[int]]],
) -> List[torch.Tensor]:
    projected: List[torch.Tensor] = []
    for input_index, paths in banks:
        weight = torch.cat([products[path] for path in paths], dim=1)
        projected.append(torch.einsum("nci,co->noi", [xs[input_index], weight]))
    return projected


_script_project_node_banks = torch.jit.script(_project_node_banks)


@torch.jit.script
def execute(
    xs: List[torch.Tensor],
    ys: List[torch.Tensor],
    cgs: List[torch.Tensor],
    left: List[torch.Tensor],
    right: List[torch.Tensor],
    cg_bonds: List[int],
    plan: List[List[int]],
    scales: List[float],
    widths: List[List[int]],
    indexed_nodes: Optional[IndexedNodes] = None,
) -> List[torch.Tensor]:
    maps = torch.jit.annotate(List[torch.Tensor], [])
    for j in range(len(cgs)):
        cg = cgs[j].to(xs[0])
        maps.append(torch.einsum("ej,ijm->eim", [ys[cg_bonds[j]], cg]))
    out = torch.jit.annotate(List[torch.Tensor], [])
    for dims in widths:
        out.append(xs[0].new_zeros((ys[0].size(0), dims[0], dims[1])))
    pending = torch.jit.annotate(Dict[int, List[torch.Tensor]], {})
    weights = torch.jit.annotate(Dict[int, List[torch.Tensor]], {})
    # Fresh products each forward; batch launches without changing path order.
    products = torch._foreach_mul(left, right)
    projected_nodes = torch.jit.annotate(List[torch.Tensor], [])
    gathered_inputs = torch.jit.annotate(Dict[int, torch.Tensor], {})
    if indexed_nodes is not None:
        _, _, banks, _ = indexed_nodes
        projected_nodes = _script_project_node_banks(xs, products, banks)
    for j in range(len(plan)):
        info = plan[j]
        input_index = info[0]
        x = xs[input_index]
        b = maps[info[1]]
        w = products[j]
        has_node_projection = False
        if indexed_nodes is not None:
            node_indices, gather_indices, _, path_projections = indexed_nodes
            stream = gather_indices[input_index]
            if stream >= 0:
                bank, offset, width = path_projections[j]
                if bank >= 0:
                    x = projected_nodes[bank].narrow(1, offset, width).index_select(0, node_indices[stream])
                    has_node_projection = True
                else:
                    if input_index not in gathered_inputs:
                        gathered_inputs[input_index] = x.index_select(0, node_indices[stream])
                    x = gathered_inputs[input_index]
        if info[3] == 1:
            h = x if has_node_projection else torch.einsum("eci,co->eoi", [x, w])
            v = torch.einsum("eoi,eim->eom", [h, b])
        else:
            h = torch.einsum("eci,eim->ecm", [x, b])
            if info[4] >= 0:
                key = info[4]
                if key not in pending:
                    pending[key] = torch.jit.annotate(List[torch.Tensor], [])
                    weights[key] = torch.jit.annotate(List[torch.Tensor], [])
                pending[key].append(h)
                weights[key].append(w)
                if info[5] == 0:
                    continue
                h = torch.cat(pending[key], 1)
                w = torch.cat(weights[key], 0)
                del pending[key]
                del weights[key]
            v = torch.einsum("ecm,co->eom", [h, w])
        k = info[2]
        if indexed_nodes is None:
            out[k] = out[k] + scales[j] * v
        elif torch.is_grad_enabled():
            out[k] = torch.add(out[k], v, alpha=scales[j])
        else:
            out[k].add_(v, alpha=scales[j])
    return out


def _indexed_projection_plan(module, keys, *, cost_order=False, separate_outputs=False):
    gather_indices = [stream if stream < 2 else -1 for stream, _ in keys]
    paths_by_carrier = {}
    for path, (stream, carrier, _, kind, output, _) in enumerate(module.path_specs):
        if stream >= 2:
            continue
        cin, cout = module.left_weights[path].shape
        # On well-connected graphs the same node projection is reused across
        # many edges. Move it before the gather when its magnetic footprint
        # is no wider than the angular-first intermediate.
        projected_width = cout * (2 * carrier[0] + 1)
        angular_width = cin * (2 * output[0] + 1)
        if carrier[0] < output[0] or (cost_order and projected_width <= angular_width):
            key = (carrier, kind, output) if separate_outputs else (carrier,)
            paths_by_carrier.setdefault(key, []).append(path)

    banks = []
    projections = [(-1, 0, 0)] * len(module.path_specs)
    for (carrier, *_), paths in paths_by_carrier.items():
        offset = 0
        for path in paths:
            width = module.left_weights[path].shape[1]
            projections[path] = (len(banks), offset, width)
            offset += width
        banks.append((keys.index((0, carrier)), paths))
    return gather_indices, banks, projections


def _indexed_plan(module):
    if not hasattr(module, "_indexed_projection_plan"):
        keys = [(stream, carrier) for stream, widths in enumerate(module.input_stream_widths) for carrier in widths]
        module._indexed_projection_plan = (keys, *_indexed_projection_plan(module, keys))
    return module._indexed_projection_plan


def ordered_training_tp(self, inputs, bond, node_indices=None):
    """Execute the TP instruction plan with optional indexed node streams.

    The cached plan contains indices, dimensions and scales only. Parameter and
    buffer tensors are read fresh each call; all edge counts use the same plan.
    """
    # CP has no late-completion channel banking. Keep each instruction's
    # own factorized paths in their original order.
    group = False
    if not hasattr(self, "_script_plan") or self._script_plan[0] != group:
        xkeys = [(s, c) for s, w in enumerate(self.input_stream_widths) for c in w]
        xmap = {k: i for i, k in enumerate(xkeys)}
        ckeys = {}
        cgindices = []
        cgbonds = []
        plan = []
        scales = []
        carriers = list(self.output_widths)
        widths = [[self.output_widths[c], 2 * c[0] + 1] for c in carriers]
        widths.append([self.gate_width, 1])
        banks = {}
        for p, (s, c, l, kind, oc, scale) in enumerate(self.path_specs):
            cgkey = (c[0], l, oc[0])
            if cgkey not in ckeys:
                ckeys[cgkey] = len(cgindices)
                cgindices.append(p)
                cgbonds.append(l)
            project = c[0] < oc[0]
            plan.append(
                [
                    xmap[s, c],
                    ckeys[cgkey],
                    len(carriers) if kind == "gate" else carriers.index(oc),
                    int(project),
                    -1,
                    1,
                ]
            )
            scales.append(float(scale))
        self._script_plan = (
            group,
            xkeys,
            cgindices,
            cgbonds,
            plan,
            scales,
            widths,
            carriers,
        )
    _, keys, indices, cgbonds, plan, scales, widths, carriers = self._script_plan
    args = (
        [inputs[s][c] for s, c in keys],
        [bond[l].squeeze(-2) for l in range(self.bond_lmax + 1)],
        [getattr(self, f"cg_{p}") for p in indices],
        list(self.left_weights),
        list(self.right_weights),
        cgbonds,
        plan,
        scales,
        widths,
    )
    if node_indices is not None:
        _, gather_indices, banks, projections = _indexed_plan(self)
        values = execute(*args, (list(node_indices), gather_indices, banks, projections))
    else:
        values = execute(*args)
    gate = values[-1]
    out = {}
    offset = 0
    for c, value in zip(carriers, values):
        l, p = c
        if l == 0:
            value = F.silu(value) if p > 0 else torch.tanh(value)
        else:
            n = self.output_widths[c]
            value = value * torch.sigmoid(gate[:, offset : offset + n])
            offset += n
        out[c] = value
    assert offset == self.gate_width
    return out
