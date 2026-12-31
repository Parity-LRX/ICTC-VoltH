"""Group graph tensor-product paths by output carrier and contraction order."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from ._ordered_tp_training import _indexed_plan, _indexed_projection_plan, _script_project_node_banks


_WORKSPACE_BYTES = 128 * 2**20


@dataclass(frozen=True)
class _FeatureSlice:
    stream: int
    carrier: tuple[int, int]
    offset: int
    channels: int

    def gradient(self, node, edge):
        source = node if self.stream == 0 else edge
        components = 2 * self.carrier[0] + 1
        rows = source[:, self.offset:self.offset + self.channels * components]
        return rows.reshape(-1, components, self.channels).transpose(1, 2)


@triton.jit(do_not_specialize=["E", "NODE_WIDTH", "EDGE_WIDTH", "BOND_WIDTH", "OUT_WIDTH"])
def _pack(
    NODE, EDGE, BOND, SRC, DST, PATHS, OUT, E,
    NODE_WIDTH, EDGE_WIDTH, BOND_WIDTH,
    M: tl.constexpr, OUT_WIDTH, ROWS: tl.constexpr, C_TILE: tl.constexpr, M_TILE: tl.constexpr,
):
    path = tl.program_id(1)
    stream = tl.load(PATHS + path * 6)
    offset = tl.load(PATHS + path * 6 + 1)
    channels = tl.load(PATHS + path * 6 + 2)
    components = tl.load(PATHS + path * 6 + 3)
    angular = tl.load(PATHS + path * 6 + 4)
    column = tl.load(PATHS + path * 6 + 5)
    start = tl.program_id(2) * C_TILE
    if start < channels:
        edge = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
        magnetic = tl.arange(0, M_TILE)
        channel = start + tl.arange(0, C_TILE)
        valid = (edge < E)[:, None] & (channel < channels)[None, :]
        if stream == 2:
            x = EDGE + edge * EDGE_WIDTH
        elif stream == 0:
            node = tl.load(SRC + edge, edge < E, 0)
            x = NODE + node * NODE_WIDTH
        else:
            node = tl.load(DST + edge, edge < E, 0)
            x = NODE + node * NODE_WIDTH
        valid_magnetic = (edge[:, None] < E) & (magnetic[None, :] < M)
        value = tl.full((ROWS, M_TILE, C_TILE), 0, tl.float32)
        # Reuse each gathered feature across the output magnetic components.
        for k in range(components):
            feature = tl.load(x[:, None] + offset + k * channels + channel[None, :], valid, 0)
            coupling = tl.load(
                BOND + edge[:, None] * BOND_WIDTH + angular + k * M + magnetic[None, :], valid_magnetic, 0,
            )
            value += feature[:, None, :] * coupling[:, :, None]
        row = edge[:, None] * M + magnetic[None, :]
        tl.store(
            OUT + row[:, :, None] * OUT_WIDTH + column + channel[None, None, :], value,
            valid[:, None, :] & (magnetic[None, :, None] < M),
        )


@triton.jit(do_not_specialize=[
    "E", "NODE_WIDTH", "EDGE_WIDTH", "BOND_WIDTH", "OUT_WIDTH", "NEED_NODE", "NEED_EDGE", "K_GROUPS",
])
def _unpack(
    GRAD, BOND, SRC, DST, PATHS, NODE, EDGE, E,
    NODE_WIDTH, EDGE_WIDTH, BOND_WIDTH,
    M: tl.constexpr, OUT_WIDTH, NEED_NODE, NEED_EDGE,
    PROJECTED: tl.constexpr, K_GROUPS, K_TILE: tl.constexpr, ROWS: tl.constexpr, C_TILE: tl.constexpr,
):
    path = tl.program_id(1)
    stream = tl.load(PATHS + path * 6)
    offset = tl.load(PATHS + path * 6 + 1)
    channels = tl.load(PATHS + path * 6 + 2)
    components = tl.load(PATHS + path * 6 + 3)
    angular = tl.load(PATHS + path * 6 + 4)
    column = tl.load(PATHS + path * 6 + 5)
    stride = column if PROJECTED else channels
    magnetic = tl.program_id(2) % K_GROUPS * K_TILE + tl.arange(0, K_TILE)
    start = tl.program_id(2) // K_GROUPS * C_TILE
    use_stream = (stream == 2 and NEED_EDGE) or (stream != 2 and NEED_NODE)
    if use_stream & (start < channels):
        edge = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
        channel = start + tl.arange(0, C_TILE)
        valid = (edge < E)[:, None] & (channel < channels)[None, :]
        valid_magnetic = (edge[:, None] < E) & (magnetic[None, :] < components)
        value = tl.full((ROWS, K_TILE, C_TILE), 0, tl.float32)
        for k in tl.static_range(M):
            grad_row = (edge * M + k) * OUT_WIDTH + (0 if PROJECTED else column)
            grad = tl.load(GRAD + grad_row[:, None] + channel[None, :], valid, 0)
            coupling = tl.load(
                BOND + edge[:, None] * BOND_WIDTH + angular + magnetic[None, :] * M + k, valid_magnetic, 0,
            )
            value += grad[:, None, :] * coupling[:, :, None]
        if stream == 2:
            x = EDGE + edge * EDGE_WIDTH
        elif stream == 0:
            node = tl.load(SRC + edge, edge < E, 0)
            x = NODE + node * NODE_WIDTH
        else:
            node = tl.load(DST + edge, edge < E, 0)
            x = NODE + node * NODE_WIDTH
        tl.atomic_add(
            x[:, None, None] + offset + magnetic[None, :, None] * stride + channel[None, None, :],
            value, valid[:, None, :] & (magnetic[None, :, None] < components), sem="relaxed",
        )


@triton.jit(do_not_specialize=["E", "X_WIDTH", "BOND_WIDTH", "P"])
def _projected_sum(
    X, BOND, SRC, DST, PATHS, OUT, E,
    X_WIDTH, BOND_WIDTH, P,
    M: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    edge = (index // (C * M)).to(tl.int64)
    magnetic, channel = index // C % M, index % C
    valid = edge < E
    src = tl.load(SRC + edge, valid, 0)
    dst = tl.load(DST + edge, valid, 0)
    result = tl.full((BLOCK,), 0, tl.float32)
    for path in range(P):
        stream = tl.load(PATHS + path * 6)
        offset = tl.load(PATHS + path * 6 + 1)
        components = tl.load(PATHS + path * 6 + 3)
        angular = tl.load(PATHS + path * 6 + 4)
        stride = tl.load(PATHS + path * 6 + 5)
        row = tl.where(stream == 0, src, dst)
        partial = tl.full((BLOCK,), 0, tl.float32)
        for k in range(components):
            feature = tl.load(X + row * X_WIDTH + offset + k * stride + channel, valid, 0)
            coupling = tl.load(BOND + edge * BOND_WIDTH + angular + k * M + magnetic, valid, 0)
            partial += feature * coupling
        result += partial
    tl.store(OUT + index, result, valid)


@dataclass(frozen=True)
class _AngularBank:
    paths: tuple[int, ...]
    # Stream, feature offset, channels, input magnetic width, CG-map offset,
    # and either a packed column offset or a preprojected-node stride.
    records: tuple[tuple[int, ...], ...]
    metadata: torch.Tensor
    cg: torch.Tensor
    magnetic: int
    width: int
    max_channels: int
    max_input: int
    projected: bool
    features: tuple[_FeatureSlice, ...]
    node_banks: list[tuple[int, list[int]]]
    training: bool

    def rows_per_tile(self):
        # The CG maps and packed rows (or their adjoints) coexist for a tile.
        row_bytes = 4 * (self.cg.shape[1] + self.magnetic * self.width)
        return max(1, _WORKSPACE_BYTES // row_bytes)

    def tiles(self, rows):
        span = self.rows_per_tile()
        for start in range(0, rows, span):
            stop = min(rows, start + span)
            yield slice(start, stop), slice(start * self.magnetic, stop * self.magnetic)

    def pack(self, node, edge, maps, src, dst):
        rows = src.numel()
        packed = maps.new_empty(rows * self.magnetic, self.width)
        # Training repacks the same inputs for the weight adjoint. A narrower
        # channel tile gives each thread block more edge rows.
        channel_tile = min(16 if self.training else 32, triton.next_power_of_2(self.max_channels))
        magnetic_tile = triton.next_power_of_2(self.magnetic)
        tile_elements = 2048 if self.training else 512
        row_tile = max(1, tile_elements // (channel_tile * magnetic_tile))
        grid = (
            triton.cdiv(rows, row_tile), len(self.paths),
            triton.cdiv(self.max_channels, channel_tile),
        )
        with torch.cuda.device(packed.device):
            _pack[grid](
                node, edge, maps, src, dst, self.metadata, packed, rows,
                node.shape[1], edge.shape[1], maps.shape[1], self.magnetic, self.width,
                row_tile, channel_tile, magnetic_tile,
                enable_fp_fusion=self.training,
            )
        return packed

    def unpack(self, gradient, maps, src, dst, node, edge, need_node, need_edge):
        rows = src.numel()
        channel_tile = min(32, triton.next_power_of_2(self.max_channels))
        # A fixed adjoint tile shares compiled code across input ranks.
        magnetic_tile = 8
        magnetic_groups = triton.cdiv(self.max_input, magnetic_tile)
        row_tile = max(1, 2048 // (channel_tile * magnetic_tile))
        grid = (
            triton.cdiv(rows, row_tile), len(self.paths), magnetic_groups * triton.cdiv(self.max_channels, channel_tile),
        )
        with torch.cuda.device(gradient.device):
            _unpack[grid](
                gradient.contiguous(), maps, src, dst, self.metadata, node, edge,
                rows, node.shape[1], edge.shape[1], maps.shape[1], self.magnetic, self.width,
                need_node, need_edge, self.projected, magnetic_groups, magnetic_tile, row_tile, channel_tile,
                num_warps=8, enable_fp_fusion=True,
            )

    def reference_pack(self, blocks_by_offset, maps, src, dst):
        blocks = []
        for stream, offset, _, components, angular, _ in self.records:
            value = blocks_by_offset[2 if stream == 2 else 0, offset]
            if stream != 2:
                value = value.index_select(0, (src, dst)[stream])
            coupling = maps[:, angular:angular + components * self.magnetic]
            blocks.append(torch.bmm(
                coupling.reshape(-1, components, self.magnetic).transpose(1, 2),
                value.transpose(1, 2),
            ))
        return torch.cat(blocks, dim=-1).reshape(-1, self.width)

    def project(self, node, edge, bond, weight, src, dst):
        if src.numel() <= self.rows_per_tile():
            return self.pack(node, edge, bond @ self.cg, src, dst) @ weight
        result = node.new_empty(src.numel() * self.magnetic, weight.shape[1])
        for edges, output in self.tiles(src.numel()):
            maps = bond[edges] @ self.cg
            packed = self.pack(node, edge[edges], maps, src[edges], dst[edges])
            torch.mm(packed, weight, out=result[output])
            del packed, maps
        return result


class _AngularProjections(torch.autograd.Function):
    @staticmethod
    def forward(ctx, node, edge, bond, src, dst, banks, layout, *parameters):
        ctx.save_for_backward(node, edge, bond, src, dst, *parameters)
        ctx.set_materialize_grads(False)
        ctx.banks, ctx.layout = banks, layout
        weights = parameters[:len(banks)]
        return tuple(bank.project(node, edge, bond, weight, src, dst) for bank, weight in zip(banks, weights))

    @staticmethod
    def backward(ctx, *gradients):
        node, edge, bond, src, dst, *parameters = ctx.saved_tensors
        banks, layout = ctx.banks, ctx.layout
        count = len(banks)
        need_bond = ctx.needs_input_grad[2]
        needs = ctx.needs_input_grad[7:]
        need_weights, need_features = needs[:count], needs[count:]
        active = [(index, bank, grad) for index, (bank, grad) in enumerate(zip(banks, gradients)) if grad is not None]
        if torch.is_grad_enabled():
            # Local VJPs must treat input slots independently even if a
            # feature already depends on this layer's bond geometry.
            bond = bond.view_as(bond)
            parameters = [value.view_as(value) for value in parameters]
            weights, features = parameters[:count], parameters[count:]
            blocks = {(item.stream, item.offset): value for item, value in zip(layout, features, strict=True)}
            outputs = [
                (bank.reference_pack(blocks, bond @ bank.cg, src, dst) @ weights[index], grad)
                for index, bank, grad in active
            ]
            outputs = [(value, grad) for value, grad in outputs if value.requires_grad]
            if not outputs:
                return (None,) * (7 + len(parameters))
            inputs = [tensor for tensor, need in zip(parameters, needs) if need]
            grads = iter(torch.autograd.grad(
                [value for value, _ in outputs], [bond, *inputs] if need_bond else inputs,
                [grad for _, grad in outputs],
                create_graph=True, allow_unused=True,
            ))
            db = next(grads) if need_bond else None
            return None, None, db, None, None, None, None, *(next(grads) if need else None for need in needs)

        weights = parameters[:count]
        db = torch.zeros_like(bond) if need_bond and active else None
        requested = {item for item, need in zip(layout, need_features) if need}
        used = {item for _, bank, _ in active for item in bank.features if item in requested}
        dn = torch.zeros_like(node) if any(item.stream == 0 for item in used) else None
        de = torch.zeros_like(edge) if any(item.stream == 2 for item in used) else None
        dweights = [None] * count
        # Accumulate active banks into one pair of buffers. Only return a
        # gradient for carriers that the loss actually uses.
        for index, bank, gradient in active:
            used_here = used.intersection(bank.features)
            need_node = any(item.stream == 0 for item in used_here)
            need_edge = any(item.stream == 2 for item in used_here)
            weight, need_weight = weights[index], need_weights[index]
            for edges, output in bank.tiles(src.numel()):
                maps = bond[edges] @ bank.cg
                sources, targets = src[edges], dst[edges]
                grad = gradient[output]
                if need_weight:
                    # Rebuild the packed rows for the weight adjoint.
                    update = bank.pack(node, edge[edges], maps, sources, targets).T @ grad
                    previous = dweights[index]
                    dweights[index] = update if previous is None else previous.add_(update)
                if need_node or need_edge or need_bond:
                    dpacked = grad @ weight.T
                if need_node or need_edge:
                    bank.unpack(
                        dpacked, maps, sources, targets,
                        node if dn is None else dn, (edge if de is None else de)[edges], need_node, need_edge,
                    )
                if need_bond:
                    from ._angular_geometry import add_bond_gradient

                    add_bond_gradient(bank, db[edges], maps, dpacked, node, edge[edges], sources, targets)
                if need_node or need_edge or need_bond:
                    del dpacked
                del maps
        feature_gradients = tuple(
            item.gradient(dn, de) if item in used else None for item in layout
        )
        return None, None, db, None, None, None, None, *dweights, *feature_gradients


class _ProjectedAngularSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bond, src, dst, bank):
        ctx.shape = x.shape
        ctx.bank = bank
        ctx.save_for_backward(bond, src, dst, x if ctx.needs_input_grad[1] else None)
        result = x.new_empty(src.numel() * bank.magnetic, bank.width)
        with torch.cuda.device(result.device):
            for edges, output in bank.tiles(src.numel()):
                maps = bond[edges] @ bank.cg
                values = result[output]
                _projected_sum[(triton.cdiv(values.numel(), 256),)](
                    x, maps, src[edges], dst[edges], bank.metadata, values, edges.stop - edges.start,
                    x.shape[1], maps.shape[1], len(bank.paths), bank.magnetic, bank.width, 256,
                    enable_fp_fusion=False,
                )
                del maps
        return result

    @staticmethod
    def backward(ctx, gradient):
        bond, src, dst, x = ctx.saved_tensors
        bank = ctx.bank
        need_x, need_bond = ctx.needs_input_grad[:2]
        db = None
        if torch.is_grad_enabled():
            bond = bond.view_as(bond)
            maps = bond @ bank.cg
            # X is needed only for the bond adjoint. With constant bonds
            # the map is linear in X, so a zero probe suffices for dX.
            x = x.view_as(x) if need_bond else gradient.new_zeros(ctx.shape, requires_grad=True)
            result = gradient.new_zeros(gradient.shape)
            for stream, offset, channels, components, angular, stride in bank.records:
                values = torch.stack(
                    [x[:, offset + k * stride:offset + k * stride + channels] for k in range(components)],
                    dim=1,
                ).index_select(0, (src, dst)[stream])
                coupling = maps[:, angular:angular + components * bank.magnetic]
                result = result + torch.bmm(
                    coupling.reshape(-1, components, bank.magnetic).transpose(1, 2), values,
                ).flatten(0, 1)
            inputs = [value for value, need in ((x, need_x), (bond, need_bond)) if need]
            grads = iter(torch.autograd.grad(result, inputs, gradient, create_graph=True))
            dx = next(grads) if need_x else None
            db = next(grads) if need_bond else None
        else:
            dx = gradient.new_zeros(ctx.shape) if need_x else None
            db = torch.zeros_like(bond) if need_bond else None
            for edges, output in bank.tiles(src.numel()):
                maps = bond[edges] @ bank.cg
                if need_x:
                    bank.unpack(gradient[output], maps, src[edges], dst[edges], dx, dx, True, False)
                if need_bond:
                    from ._angular_geometry import add_bond_gradient

                    add_bond_gradient(bank, db[edges], maps, gradient[output], x, x, src[edges], dst[edges])
                del maps
        return dx, db, None, None, None


@dataclass(frozen=True)
class _FactorPlan:
    sizes: tuple[int, ...]
    right_sizes: tuple[int, ...]
    right_index: torch.Tensor

    @classmethod
    def prepare(cls, module, device):
        sizes, right_sizes, indices = [], [], []
        offset = 0
        for left in module.left_weights:
            rows, width = left.shape
            sizes.append(rows * width)
            right_sizes.append(width)
            indices.extend(list(range(offset, offset + width)) * rows)
            offset += width
        return cls(tuple(sizes), tuple(right_sizes), torch.tensor(indices, device=device, dtype=torch.int32))


class _FactorProducts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, *parameters):
        count = len(plan.sizes)
        left, right = parameters[:count], parameters[count:]
        packed_left = torch.cat([value.flatten() for value in left])
        packed_right = torch.cat([value.flatten() for value in right])
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(packed_left, packed_right, *parameters)
        ctx.plan = plan
        products = packed_left * packed_right.index_select(0, plan.right_index)
        return tuple(value.view_as(weight) for value, weight in zip(products.split(plan.sizes), left, strict=True))

    @staticmethod
    def backward(ctx, *gradients):
        packed_left, packed_right, *parameters = ctx.saved_tensors
        plan = ctx.plan
        count = len(plan.sizes)
        left, right = parameters[:count], parameters[count:]
        if torch.is_grad_enabled() or any(value is None for value in gradients):
            dl = tuple(None if grad is None else grad * value for grad, value in zip(gradients, right, strict=True))
            dr = tuple(
                None if grad is None else (grad * value).sum(dim=0, keepdim=True)
                for grad, value in zip(gradients, left, strict=True)
            )
        else:
            flat_grad = torch.cat([grad.flatten() for grad in gradients])
            left_grad = flat_grad * packed_right.index_select(0, plan.right_index)
            right_grad = packed_right.new_zeros(packed_right.shape).index_add_(0, plan.right_index, flat_grad * packed_left)
            dl = tuple(grad.view_as(value) for grad, value in zip(left_grad.split(plan.sizes), left, strict=True))
            dr = tuple(grad.view_as(value) for grad, value in zip(right_grad.split(plan.right_sizes), right, strict=True))
        return None, *dl, *dr


def _offsets(widths):
    result = {}
    offset = 0
    for carrier, channels in widths.items():
        result[carrier] = offset
        offset += channels * (2 * carrier[0] + 1)
    return result


def _projection_offsets(keys, node_banks, projections, indices):
    offsets = {}
    cursor = 0
    for index in indices:
        input_index, paths = node_banks[index]
        _, carrier = keys[input_index]
        stride = sum(projections[path][2] for path in paths)
        offsets[index] = (cursor, stride)
        cursor += stride * (2 * carrier[0] + 1)
    return offsets


@torch.inference_mode(False)
@torch.no_grad()
def _plan(module, sample, cost_order, training):
    cgs = tuple(getattr(module, f"cg_{p}") for p in range(len(module.path_specs)))
    signature = None if any(cg.is_inference() for cg in cgs) else (
        sample.device, torch.cuda.current_stream(sample.device).cuda_stream,
        tuple((cg._version, cg.data_ptr()) for cg in cgs),
    )
    cached = getattr(module, "_banked_angular_plan", None)
    if (signature is None or cached is None or cached[0] != signature
            or any(a is not b for a, b in zip(cached[1], cgs, strict=True))):
        # Keep the CG objects alive until the plan is replaced so object
        # identity cannot be recycled after a checkpoint or dtype change.
        cached = (signature, cgs, _FactorPlan.prepare(module, sample.device), {})
        module._banked_angular_plan = cached
    _, _, factors, plans = cached
    schedule = cost_order, training
    if schedule in plans:
        return plans[schedule]

    offsets = [_offsets(widths) for widths in module.input_stream_widths]
    keys, _, _, _ = _indexed_plan(module)
    _, node_banks, projections = _indexed_projection_plan(module, keys, cost_order=cost_order, separate_outputs=training)
    shared_banks = [] if training else node_banks
    shared_offsets = _projection_offsets(keys, node_banks, projections, range(len(shared_banks)))
    first_cg = {}
    angular_paths = {}
    for path, (stream, carrier, l, kind, output, scale) in enumerate(module.path_specs):
        first_cg.setdefault((carrier[0], l, output[0]), cgs[path])
        projected = projections[path][0] >= 0
        angular_paths.setdefault((kind, output, scale, projected), []).append(path)
    banks = []
    with torch.no_grad():
        for (kind, output, scale, projected), paths in angular_paths.items():
            records, coefficients = [], {}
            features = {}
            projected_banks = []
            projected_offsets = shared_offsets
            if projected and training:
                # Distinct output families must have independent gradient
                # dependencies. Inference can share the node GEMMs.
                indices = tuple(dict.fromkeys(projections[path][0] for path in paths))
                projected_offsets = _projection_offsets(keys, node_banks, projections, indices)
                projected_banks = [node_banks[index] for index in indices]
            width = angular_width = 0
            magnetic = 2 * output[0] + 1
            for path in paths:
                stream, carrier, l, _, _, _ = module.path_specs[path]
                channels = module.input_stream_widths[stream][carrier]
                components = 2 * carrier[0] + 1
                key = (carrier[0], l, output[0])
                if key not in coefficients:
                    coefficients[key] = angular_width
                    angular_width += components * magnetic
                if projected:
                    bank_index, offset, channels = projections[path]
                    base, stride = projected_offsets[bank_index]
                    records.append((stream, base + offset, channels, components, coefficients[key], stride))
                    width = channels
                else:
                    offset = offsets[stream][carrier]
                    records.append((stream, offset, channels, components, coefficients[key], width))
                    feature_stream = 2 if stream == 2 else 0
                    features.setdefault((feature_stream, carrier), _FeatureSlice(feature_stream, carrier, offset, channels))
                    width += channels
            cg = sample.new_zeros((module.bond_lmax + 1) ** 2, angular_width)
            for key, offset in coefficients.items():
                l = key[1]
                matrix = first_cg[key].to(sample).permute(1, 0, 2).reshape(2 * l + 1, -1)
                cg[l * l:(l + 1) * (l + 1), offset:offset + matrix.shape[1]] = matrix
            bank = _AngularBank(
                tuple(paths), tuple(records), torch.tensor(records, device=sample.device, dtype=torch.int32),
                cg, magnetic, width, max(row[2] for row in records), max(row[3] for row in records),
                projected, tuple(features.values()), projected_banks, training,
            )
            banks.append((kind, output, scale, bank))
    angular_banks = tuple(bank for _, _, _, bank in banks if not bank.projected)
    feature_layout = tuple(dict.fromkeys(item for bank in angular_banks for item in bank.features))
    plans[schedule] = (banks, factors, keys, angular_banks, feature_layout, shared_banks)
    return plans[schedule]


def _pack_features(blocks, widths):
    return torch.cat([blocks[key].transpose(1, 2).flatten(1) for key in widths], dim=1)


def _project_features(inputs, products, node_banks):
    projected = _script_project_node_banks(inputs, products, node_banks)
    return torch.cat([value.transpose(1, 2).flatten(1) for value in projected], dim=1)


def banked_graph_tp(module, streams, bond, node_indices, *, radial_weights=None):
    from .hp_runtime import _record

    node, edge = streams[0], streams[2]
    sample = next(iter(edge.values()))
    src, dst = (value.contiguous() for value in node_indices)
    training = torch.is_grad_enabled()
    if hasattr(bond, "rotations"):
        geometry = training and hasattr(bond, "vectors")
        if geometry:
            from ._bond_frame_geometry import geometry_frame_graph_tp

            output = geometry_frame_graph_tp(module, streams, bond, src, dst, radial_weights=radial_weights)
        elif training:
            from ._bond_frame_training import training_frame_graph_tp

            output = training_frame_graph_tp(module, streams, bond, src, dst, radial_weights=radial_weights)
        else:
            from ._bond_frame_tp import frame_graph_tp

            output = frame_graph_tp(module, streams, bond, src, dst, radial_weights=radial_weights)
        if output is not None:
            _record("bond_frame_geometry" if geometry else "bond_frame_training" if training else "bond_frame")
            if radial_weights is not None:
                _record("radial_fused")
            return output
    if training and any(value.requires_grad for value in bond.values()):
        _record("banked_geometry")
    else:
        _record("banked_training" if training else "banked")
    cost_order = src.numel() >= max(16384, 8 * next(iter(node.values())).shape[0])
    banks, factors, keys, angular_banks, feature_layout, shared_banks = _plan(module, sample, cost_order, training)
    with torch.no_grad():
        x_node = _pack_features(node, module.input_stream_widths[0])
        x_edge = _pack_features(edge, module.input_stream_widths[2])
    y = torch.cat([bond[l].squeeze(1) for l in range(module.bond_lmax + 1)], dim=1)
    if training:
        products = _FactorProducts.apply(factors, *module.left_weights, *module.right_weights)
    else:
        products = torch._foreach_mul(list(module.left_weights), list(module.right_weights))
    inputs = [streams[s][c] for s, c in keys]
    shared = _project_features(inputs, products, shared_banks) if shared_banks else None
    weights = tuple(torch.cat([products[p] for p in bank.paths], dim=0) for bank in angular_banks)
    if angular_banks and training:
        features = tuple(streams[item.stream][item.carrier] for item in feature_layout)
        angular_values = list(_AngularProjections.apply(
            x_node, x_edge, y, src, dst, angular_banks, feature_layout, *weights, *features,
        ))
    else:
        angular_values = None
    angular_index = 0
    out = dict.fromkeys(module.output_widths)
    gate = None
    for kind, output, scale, bank in banks:
        if bank.projected:
            x_projected = _project_features(inputs, products, bank.node_banks) if training else shared
            value = _ProjectedAngularSum.apply(x_projected, y, src, dst, bank)
        else:
            if angular_values is None:
                value = bank.project(x_node, x_edge, y, weights[angular_index], src, dst)
            else:
                value = angular_values[angular_index]
                angular_values[angular_index] = None
            angular_index += 1
        value = value.reshape(src.numel(), bank.magnetic, -1).transpose(1, 2)
        target = gate if kind == "gate" else out[output]
        if not training:
            value = value.mul_(scale) if target is None else target.add_(value, alpha=scale)
        elif target is None:
            value = value * scale
        else:
            value = torch.add(target, value, alpha=scale)
        if kind == "gate":
            gate = value
        else:
            out[output] = value
    for carrier, width in module.output_widths.items():
        if out[carrier] is None:
            out[carrier] = sample.new_zeros(src.numel(), width, 2 * carrier[0] + 1)
    if gate is None and module.gate_width:
        gate = sample.new_zeros(src.numel(), module.gate_width, 1)
    out = module._activate_paths(out, gate, owned=not training)
    if radial_weights is not None:
        for carrier, weight in zip(out, radial_weights.split(tuple(module.output_widths.values()), dim=1), strict=True):
            weight = weight.unsqueeze(-1)
            out[carrier] = out[carrier] * weight if training else out[carrier].mul_(weight)
    return out
