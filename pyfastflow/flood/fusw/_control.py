"""Control kernels of FuswProgram (``_kernels.py``): ``fusw_check``
(order-2 redo test), ``fusw_finalize`` (step budget, time, factors),
``fusw_refresh``, ``fusw_record``, ``fusw_prepare`` (state cuts, rain and
source rates) and ``fusw_codes`` (boundary codes from the grid).

Author: B.G (10/2026)
"""

from pyfastflow.core.model import Kernel

from ._common import (
    B_RAIN, B_SOURCE, BOUNDARY_CODES, C_DT, C_GROWTH, C_INFLOW, C_RAIN, C_RAIN_RATE, C_SOURCE,
    C_SOURCE_RATE, C_TIME, K_CFL_ERROR, K_CMAX0, K_CMAX1, K_REC_BASE, K_REC_OVERFLOW, K_REDO,
    K_RESTARTS, K_STEP, K_TOTAL_RESTARTS, N_BUDGET, literal, real_type, warp_reduce,
)

def check_kernel(view, config, again):
    real = real_type(config)
    gate = f"if (control[{K_REDO}] == 0u) return;" if again else ""
    if config["time_step"] == "cfl":
        body = f'''
    {real} dt2 = dt1;
    if (fabs(c1 * dt1 / dxd) >= eps) dt2 = fmin(dt1, cfl * dxd / c1);
    {real} tol = ({real})$ctx.REDO_TOLERANCE.get(0)$;
    if (dt2 * ({literal(real)(1)} + tol) < dt1 && control[{K_RESTARTS}] < {int(config["max_restarts"])}u) {{
        clock[{C_DT}] = (double)dt2;
        control[{K_REDO}] = 1u;
        control[{K_RESTARTS}] += 1u;
        control[{K_CMAX1}] = 0u;
        for (int b = 0; b < {N_BUDGET}; ++b) budget_step[b] = 0.0;
    }} else {{
        control[{K_REDO}] = 0u;
        {real} c0 = ({real})__uint_as_float(control[{K_CMAX0}]);
        clock[{C_GROWTH}] = c0 > {literal(real)(0)} && c1 > c0 ? (double)(c1 / c0) : 1.0;
    }}'''
    else:
        body = f'''
    (void)eps;
    if (c1 * ({real})$ctx.DT.get(0)$ / dxd > cfl) control[{K_CFL_ERROR}] = 1u;
    control[{K_REDO}] = 0u;'''
    text = f'''
extern "C" __global__ void fusw_check(double* clock, unsigned int* control, double* budget_step) {{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    {gate}
    {real} dxd = ({real})$ctx.grid.DX.get(0)$;
    {real} cfl = ({real})$ctx.CFL.get(0)$;
    {real} eps = ({real})$ctx.EPSILON.get(0)$;
    {real} c1 = ({real})__uint_as_float(control[{K_CMAX1}]);
    {real} dt1 = ({real})clock[{C_DT}];
    (void)dt1;{body}
}}
'''
    return Kernel(text, domain=1, grid=view["grid"])


def _series_text(config):
    linear = "1" if config["series_interp"] == "linear" else "0"
    return f'''
__device__ double fusw_series(const double* table, int n, double t) {{
    if (n <= 0) return 1.0;
    if (t <= table[0]) return table[1];
    for (int k = 1; k < n; ++k) {{
        if (t < table[2 * k]) {{
            if ({linear}) {{
                double w = (t - table[2 * k - 2]) / (table[2 * k] - table[2 * k - 2]);
                return table[2 * k - 1] + w * (table[2 * k + 1] - table[2 * k - 1]);
            }}
            return table[2 * k - 1];
        }}
    }}
    return table[2 * n - 1];
}}
'''


def _factors_text(config):
    return f'''
    double t = clock[{C_TIME}];
    clock[{C_RAIN}] = fusw_series(rain_table, {int(config["rain_series"])}, t);
    clock[{C_INFLOW}] = fusw_series(inflow_table, {int(config["inflow_series"])}, t);
    clock[{C_SOURCE}] = fusw_series(source_table, {int(config["source_series"])}, t);'''


_SERIES_ARGS = "const double* rain_table, const double* inflow_table, const double* source_table"


FINALIZE_BLOCK = 32 * ((N_BUDGET + 31) // 32)


def finalize_kernel(config):
    text = _series_text(config) + f'''
extern "C" __global__ void fusw_finalize(
        double* clock, unsigned int* control, double* budget, double* budget_step,
        {_SERIES_ARGS}) {{
    int b = threadIdx.x;
    if (b < {N_BUDGET}) {{
        double add = budget_step[b];
        if (b == {B_RAIN}) add += clock[{C_DT}] * clock[{C_RAIN}] * clock[{C_RAIN_RATE}];
        if (b == {B_SOURCE}) add += clock[{C_DT}] * clock[{C_SOURCE}] * clock[{C_SOURCE_RATE}];
        budget[b] += add;
        budget_step[b] = 0.0;
    }}
    __syncthreads();
    if (b != 0) return;
    clock[{C_TIME}] += clock[{C_DT}];
    control[{K_STEP}] += 1u;
    control[{K_TOTAL_RESTARTS}] += control[{K_RESTARTS}];
    control[{K_RESTARTS}] = 0u;
    control[{K_REDO}] = 0u;
    control[{K_CMAX0}] = 0u;
    control[{K_CMAX1}] = 0u;{_factors_text(config)}
}}
'''
    return Kernel(text, domain=FINALIZE_BLOCK, block=FINALIZE_BLOCK)


def refresh_kernel(config):
    text = _series_text(config) + f'''
extern "C" __global__ void fusw_refresh(double* clock, unsigned int* control, {_SERIES_ARGS}) {{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    control[{K_CMAX0}] = 0u;
    control[{K_CMAX1}] = 0u;
    control[{K_REDO}] = 0u;
    control[{K_RESTARTS}] = 0u;
    clock[{C_RAIN_RATE}] = 0.0;
    clock[{C_SOURCE_RATE}] = 0.0;{_factors_text(config)}
}}
'''
    return Kernel(text, domain=1)


def record_width(config):
    return 2 + 3 * int(config["n_probes"]) + N_BUDGET


def record_kernel(config):
    real = real_type(config)
    n_probes = int(config["n_probes"])
    capacity = int(config["record_capacity"])
    width = record_width(config)
    text = f'''
extern "C" __global__ void fusw_record(
        const {real}* h, const {real}* u, const {real}* v, const int* probe_index,
        const double* clock, unsigned int* control, const double* budget, double* records) {{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t > {n_probes}) return;
    int every = $ctx.RECORD_INTERVAL.get(0)$;
    unsigned int step = control[{K_STEP}];
    if (every <= 0 || step % (unsigned int)every != 0u) return;
    long long row = (long long)(step / (unsigned int)every) - (long long)control[{K_REC_BASE}] - 1;
    if (row < 0) return;
    if (row >= {capacity}) {{
        if (t == 0) control[{K_REC_OVERFLOW}] = 1u;
        return;
    }}
    double* r = records + row * {width};
    if (t == 0) {{
        r[0] = clock[{C_TIME}];
        r[1] = clock[{C_DT}];
        for (int b = 0; b < {N_BUDGET}; ++b) r[{2 + 3 * n_probes} + b] = budget[b];
    }} else {{
        int p = t - 1;
        int j = probe_index[p];
        r[2 + p] = (double)h[j];
        r[{2 + n_probes} + p] = (double)u[j];
        r[{2 + 2 * n_probes} + p] = (double)v[j];
    }}
}}
'''
    return Kernel(text, domain=n_probes + 1)


def prepare_kernel(view, config):
    real = real_type(config)
    c = literal(real)
    n = int(config["nx"]) * int(config["ny"])
    text = warp_reduce(real) + f'''
extern "C" __global__ void fusw_prepare({real}* h, {real}* u, {real}* v, double* clock) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double rain = 0.0, source = 0.0;
    if (i < {n}) {{
        {real} he = ({real})$ctx.HE_CA.get(0)$;
        {real} ve = ({real})$ctx.VE_CA.get(0)$;
        bool act = $ctx.grid.is_active(i)$;
        if (!act || h[i] <= he) {{
            h[i] = {c(0)}; u[i] = {c(0)}; v[i] = {c(0)};
        }} else {{
            if (fabs(u[i]) <= ve) u[i] = {c(0)};
            if (fabs(v[i]) <= ve) v[i] = {c(0)};
        }}
        if (act) {{
            double dx = (double)$ctx.grid.DX.get(0)$;
            rain = (double)$ctx.RAIN.get(i)$ * dx * dx;
            source = (double)$ctx.SOURCE.get(i)$;
        }}
    }}
    if (__any_sync(0xffffffffu, rain != 0.0 || source != 0.0)) {{
        rain = fusw_warp_sum(rain);
        source = fusw_warp_sum(source);
        if ((threadIdx.x & 31) == 0) {{
            if (rain != 0.0) atomicAdd(&clock[{C_RAIN_RATE}], rain);
            if (source != 0.0) atomicAdd(&clock[{C_SOURCE_RATE}], source);
        }}
    }}
}}
'''
    return Kernel(text, domain=n, grid=view["grid"])


def codes_kernel(view, config):
    n = int(config["nx"]) * int(config["ny"])
    outlet = BOUNDARY_CODES[config["outlet_type"]]
    text = f'''
extern "C" __global__ void fusw_codes(unsigned char* boundary_type) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n}) return;
    unsigned char code = {BOUNDARY_CODES["wall"]};
    if ($ctx.grid.is_active(i)$ && $ctx.grid.can_out(i)$) {{
        int faces = 0;
        for (int k = 0; k < 4; ++k) faces += $ctx.grid.neighbour(i, k)$ < 0 ? 1 : 0;
        code = faces > 0 ? {outlet} : {BOUNDARY_CODES["sink"]};
    }}
    boundary_type[i] = code;
}}
'''
    return Kernel(text, domain=n, grid=view["grid"])
