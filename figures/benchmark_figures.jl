# Benchmark figures: throughput per GPU x kernel variant x population storage, the
# roofline, and the IBM throughput before / after fusing its kernels. Input columns are
# aggregated from results/benchmarks/summary.csv by figures/data_benchmarks.py.

# Storage keeps one colour in every figure, in the palette's validated order
# (blue, orange, aqua, yellow pass the adjacent-pair colour-blind checks on the dark
# surface; on the roofline storage is also told apart by position and direct labels).
const STORAGE_ORDER = ["float32", "float64", "float16s", "float16c"]
const STORAGE_COLOR = Dict("float32" => BLUE, "float64" => ORANGE,
                           "float16s" => AQUA, "float16c" => YELLOW)
const STORAGE_LABEL = Dict("float32" => "float32", "float64" => "float64",
                           "float16s" => "16-bit float16s", "float16c" => "16-bit float16c")
storage_color(s) = get(STORAGE_COLOR, s, INK2)
storage_label(s) = get(STORAGE_LABEL, s, s)

const VARIANT_ORDER = ["cuda-naive", "cuda-tiled", "cuda-aa", "cupy"]
const VARIANT_LABEL = Dict("cuda-naive" => "naive (two arrays)", "cuda-tiled" => "tiled",
                           "cuda-aa" => "AA (one array)", "cupy" => "CuPy array code")
const VARIANT_MARKER = Dict("cuda-naive" => :circle, "cuda-tiled" => :rect,
                            "cuda-aa" => :utriangle, "cupy" => :diamond)
variant_label(v) = get(VARIANT_LABEL, v, v)

const GPU_LABEL = Dict("rtx3050-6gb-laptop" => "RTX 3050 6 GB Laptop GPU", "l4" => "NVIDIA L4")
gpu_label(slug) = get(GPU_LABEL, String(slug), String(slug))
lattice_title(d) = d == 2 ? "D2Q9 (2D)" : "D3Q19 (3D)"

"""
Bars at x = variant, dodged by storage: `med` as the bar, `lo`..`hi` as a whisker
(the spread over grid sizes), the median printed above.
"""
function storage_bars!(ax, variants, storages, med, lo, hi, fmt; label_floor = -Inf)
    vs = ordered(unique(variants), VARIANT_ORDER)
    ss = ordered(unique(storages), STORAGE_ORDER)
    slot = 0.8 / length(ss)
    x = [findfirst(==(v), vs) + (findfirst(==(s), ss) - (length(ss) + 1) / 2) * slot
         for (v, s) in zip(variants, storages)]
    barplot!(ax, x, med; width = 0.88 * slot, gap = 0, color = storage_color.(storages))
    ok = findall(i -> isfinite(lo[i]) && isfinite(hi[i]), eachindex(x))
    rangebars!(ax, x[ok], lo[ok], hi[ok]; color = INK2, whiskerwidth = 8, linewidth = 1.2)
    top = [max(isfinite(h) ? max(m, h) : m, label_floor) for (m, h) in zip(med, hi)]
    text!(ax, x, top; text = fmt.(med), align = (:center, :bottom), offset = (0, 3),
          color = INK2, fontsize = 11)
    ax.xgridvisible = false
    ax.xticks = (1:length(vs), variant_label.(vs))
end

"Range of `v` as text: \"92–99\" (or one number when equal), rounded to `d` digits."
function span(v; d = 0, suffix = "")
    lo, hi = extrema(v)
    f = x -> d == 0 ? string(round(Int, x)) : string(round(x; digits = d))
    return (f(lo) == f(hi) ? f(lo) : "$(f(lo))–$(f(hi))") * suffix
end

"Speed-up of `storage` over float32 for every (dim, variant) measured with both."
function speedups(dims, variants, storages, mlups, storage)
    out = Float64[]
    for i in findall(==(storage), storages)
        j = findfirst(k -> storages[k] == "float32" && dims[k] == dims[i] && variants[k] == variants[i],
                      eachindex(storages))
        j === nothing || push!(out, mlups[i] / mlups[j])
    end
    return out
end

"Title from the data: the 16-bit speed-up when measured, else the float32 bandwidth share."
function throughput_title(gpu, dims, variants, storages, mlups, pct)
    head = "$(gpu_label(gpu)): "
    gain = speedups(dims, variants, storages, mlups, "float16s")
    isempty(gain) || return head * "16-bit storage gives $(span(gain; d = 1))× the float32 MLUPS"
    f32 = findall(==("float32"), storages)
    isempty(f32) && return head * "throughput of the CUDA kernels"
    return head * "float32 kernels stream at $(span(pct[f32])) % of the measured copy bandwidth"
end

const STORAGE_NOTE = Dict(
    "float32" => "memory-bound",
    "float16s" => "memory-bound: half the bytes, hardware conversion",
    "float16c" => "compute-bound: its 1-4-11 encode / decode is integer work in software",
    "float64" => "compute-bound: 1/64-rate FP64 arithmetic on this GPU",
)

"One subtitle line: each storage's share of the copy bandwidth and why."
function bandwidth_line(storages, pct)
    parts = String[]
    for s in ordered(unique(storages), STORAGE_ORDER)
        k = findall(==(s), storages)
        note = get(STORAGE_NOTE, s, "")
        push!(parts, "$s $(span(pct[k])) %" * (isempty(note) ? "" : " ($note)"))
    end
    lines = [join(parts[i:min(i + 1, end)], "; ") for i in 1:2:length(parts)]  # two per line
    return "Share of copy bandwidth: " * join(lines, ";\n") * "."
end

"""
MLUPS (top) and % of the measured copy bandwidth (bottom) per kernel variant and
storage; one column per lattice. `g` holds the columns of
`data_benchmarks.throughput_table`.
"""
function benchmark_throughput(stem, gpu, g)
    dims, variants, storages = Int.(g["dim"]), String.(g["variant"]), String.(g["storage"])
    with_theme(lbm_theme()) do
        cols = sort(unique(dims))
        fig = Figure(size = (720 * length(cols) + 120, 900))
        sub = "Bar: median over grid sizes (grids that fit in L2 left out); whisker: range over sizes. Dashed line: 100 % = measured device-to-device copy bandwidth (read + write), re-measured before each run.\n" *
              bandwidth_line(storages, g["pct_med"])
        titles!(fig, throughput_title(gpu, dims, variants, storages, g["mlups_med"], g["pct_med"]), sub)
        for (c, d) in enumerate(cols)
            r = findall(==(d), dims)
            top = Axis(fig[3, c]; title = lattice_title(d), ylabel = "throughput [MLUPS]",
                       yautolimitmargin = (0, 0.12))
            storage_bars!(top, variants[r], storages[r], g["mlups_med"][r], g["mlups_lo"][r],
                          g["mlups_hi"][r], v -> string(round(Int, v)))
            bottom = Axis(fig[4, c]; ylabel = "achieved / copy bandwidth [%]",
                          yticks = 0:20:100, yautolimitmargin = (0, 0.12))
            hlines!(bottom, [100]; color = INK2, linestyle = :dash, linewidth = 1)
            storage_bars!(bottom, variants[r], storages[r], g["pct_med"][r], g["pct_lo"][r],
                          g["pct_hi"][r], v -> "$(round(Int, v)) %"; label_floor = 100)  # clear of the line
            ylims!(top; low = 0)
            ylims!(bottom; low = 0)
        end
        present = ordered(unique(storages), STORAGE_ORDER)
        Legend(fig[5, :], [PolyElement(color = storage_color(s)) for s in present],
               storage_label.(present), "population storage"; orientation = :horizontal,
               titleposition = :left)
        save_both(fig, stem)
    end
end

# ---------------------------------------------------------------- roofline

const AI_RANGE = (0.25, 200.0)
"FP64 runs at 1/64 of the FP32 rate on consumer Ampere / Ada GPUs (GA10x, AD10x)."
const FP64_RATIO = 1 / 64

"Bandwidth roof up to the FP32 and FP64 compute roofs, with labels."
function draw_roofs!(ax, bw, peak; fp64 = true)
    ai = exp10.(range(log10.(AI_RANGE)..., length = 300))
    lines!(ax, ai, min.(bw .* ai, peak); color = INK, linewidth = 2)
    if fp64  # only where float64 was measured: elsewhere it would be an unexplained line
        lines!(ax, ai, min.(bw .* ai, FP64_RATIO * peak); color = INK2, linewidth = 1.5,
               linestyle = :dash)
        text!(ax, AI_RANGE[2], FP64_RATIO * peak; text = "FP64 roof (1/64 of FP32)",
              align = (:right, :bottom), offset = (-4, 4), color = INK2, fontsize = 12)
    end
    a0 = sqrt(3 * peak / bw)  # between the LBM points (~1-5 FLOP/byte) and the ridge
    text!(ax, a0, bw * a0; text = "copy bandwidth $(round(Int, bw)) GB/s",
          align = (:left, :top), offset = (8, -6), color = INK2, fontsize = 12)
    # One label on the flat roof (right-aligned, so it never runs off the axis) carries
    # both the peak and the ridge point, which is marked by the dot.
    ridge = round(Int, peak / bw)
    text!(ax, AI_RANGE[2], peak; align = (:right, :bottom), offset = (-4, 4), color = INK2, fontsize = 12,
          text = L"FP32 peak $\approx %$(sig(peak / 1000, 2))$ TFLOP/s; ridge (dot) at %$ridge FLOP/byte")
    scatter!(ax, [peak / bw], [peak]; color = INK, marker = :circle, markersize = 8)
end

"Sideways nudge (factor on the intensity) per variant, so equal points stay visible."
const VARIANT_NUDGE = Dict("cuda-naive" => 0.9, "cuda-tiled" => 1.0, "cuda-aa" => 1.11, "cupy" => 1.0)

"Points coloured by storage, shaped by variant; one direct label per storage (and CuPy)."
function roofline_points!(ax, variants, storages, ai, gflops, bw, peak)
    for (v, s, a, g) in zip(variants, storages, ai, gflops)
        scatter!(ax, [a * get(VARIANT_NUDGE, v, 1.0)], [g]; color = storage_color(s),
                 marker = get(VARIANT_MARKER, v, :star5), markersize = 14,
                 strokecolor = SURFACE, strokewidth = 1.5)
    end
    for i in findall(==("cupy"), variants)
        share = round(Int, 100 * gflops[i] / min(bw * ai[i], peak))
        text!(ax, ai[i], gflops[i]; text = "CuPy array code, $(storages[i]): $share % of roof",
              align = (:left, :center), offset = (12, 0), color = INK2, fontsize = 12)
    end
    for s in unique(storages)
        k = findall(i -> storages[i] == s && startswith(variants[i], "cuda-"), eachindex(storages))
        isempty(k) && continue
        roof = min.(bw .* ai[k], s == "float64" ? FP64_RATIO * peak : peak)
        lo, hi = round.(Int, 100 .* extrema(gflops[k] ./ roof))
        share = lo == hi ? "$lo" : "$(lo)–$(hi)"
        label = "$(storage_label(s)): $share % of roof"
        if s == "float16s"  # shares its intensity with float16c: label above-left, the other below-right
            text!(ax, ai[k[1]] * 0.9, maximum(gflops[k]); text = label, align = (:right, :bottom),
                  offset = (-10, 6), color = INK2, fontsize = 12)
        else
            text!(ax, ai[k[1]] * 1.11, maximum(gflops[k]); text = label, align = (:left, :top),
                  offset = (12, -6), color = INK2, fontsize = 12)
        end
    end
end

"""
Roofline per lattice: measured GFLOP/s against arithmetic intensity (FLOP per DRAM
byte, from the FLOP count in benchmarks/collect_benchmarks.py) under the measured copy
bandwidth and the FP32 / FP64 compute roofs.
"""
function benchmark_roofline(stem, gpu, roof, p)
    bw, peak = Float64(roof["copy_peak_gbs"]), Float64(roof["fp32_peak_gflops"])
    dims, variants, storages = Int.(p["dim"]), String.(p["variant"]), String.(p["storage"])
    ai, gflops = Float64.(p["ai"]), Float64.(p["gflops"])
    with_theme(lbm_theme()) do
        cols = sort(unique(dims))
        fig = Figure(size = (680 * length(cols) + 60, 760))
        lo, hi = extrema(ai)
        need = lo == hi ? "$(sig(lo, 3))" : "$(sig(lo, 3))–$(sig(hi, 3))"
        titles!(fig, "Roofline, $(gpu_label(gpu)): LBM needs $need FLOP/byte, far left of the ridge at $(round(Int, peak / bw)), so memory bandwidth sets the speed",
                "FLOP per update counted by hand (≈ 20 per population, FMA = 2; the integer encode / decode of float16c is not counted), DRAM bytes = 2 Q × storage size.\n" *
                "Each point: median over grid sizes (grids that fit in L2 left out); kernels nudged sideways so equal points stay visible.")
        for (c, d) in enumerate(cols)
            r = findall(==(d), dims)
            ax = Axis(fig[3, c]; xscale = log10, yscale = log10, title = lattice_title(d),
                      xlabel = "arithmetic intensity [FLOP / byte]",
                      ylabel = "performance [GFLOP/s]",
                      limits = (AI_RANGE, (minimum(gflops) / 4, 4 * peak)))
            draw_roofs!(ax, bw, peak; fp64 = "float64" in storages)
            roofline_points!(ax, variants[r], storages[r], ai[r], gflops[r], bw, peak)
        end
        present = ordered(unique(variants), VARIANT_ORDER)
        Legend(fig[4, :], [MarkerElement(marker = get(VARIANT_MARKER, v, :star5), color = INK2,
                                         markersize = 12) for v in present],
               variant_label.(present), "kernel"; orientation = :horizontal, titleposition = :left)
        save_both(fig, stem)
    end
end

# ---------------------------------------------------------------- IBM throughput

"""
IBM throughput of the previous release (git HEAD) against the fused kernels, one pair
of bars per configuration; the empty-domain MLUPS of the same grid is the dashed tick,
and the share of it each version keeps is printed beside its bar.
"""
function ibm_throughput(stem, configs, before, after, before_empty, after_empty)
    labels = String.(configs)
    n, gain = length(labels), after ./ before
    with_theme(lbm_theme()) do
        fig = Figure(size = (1300, 260 + 120 * n))
        titles!(fig, "Fused IBM kernels: $(span(gain; d = 1))× the throughput of the previous release, $(span(100 .* after ./ after_empty)) % of the empty-domain speed (was $(span(100 .* before ./ before_empty)) %)",
                "MLUPS of the full step (stream–collide + immersed boundary) on the same grid and GPU. Dashed tick: the same grid without the body (empty domain).")
        w = label_column!(fig[3, 1], labels)
        ax = Axis(fig[3, 2]; xlabel = "throughput [MLUPS]", yticks = 1:n, yticklabelsvisible = false,
                  yticksvisible = false, yreversed = true, ygridvisible = false,
                  limits = (nothing, (0.4, n + 0.6)), xautolimitmargin = (0, 0.05))
        colsize!(fig.layout, 1, Fixed(w))
        for (y, v, e, c) in ((-0.2, before, before_empty, BODY), (0.2, after, after_empty, BLUE))
            barplot!(ax, (1:n) .+ y, v; direction = :x, width = 0.36, color = c)
            linesegments!(ax, [Point2f(e[i], i + y + d) for i in 1:n for d in (-0.2, 0.2)];
                          color = INK, linestyle = :dash, linewidth = 1.5)
        end
        # Inside the bars, so the empty-domain ticks never cross the text.
        text!(ax, before, (1:n) .- 0.2; text = ["$(round(Int, 100 * before[i] / before_empty[i])) % of empty" for i in 1:n],
              align = (:right, :center), offset = (-10, 0), color = INK, fontsize = 13)
        text!(ax, after, (1:n) .+ 0.2; text = ["$(round(Int, 100 * after[i] / after_empty[i])) % of empty, $(sig(gain[i], 2))× faster" for i in 1:n],
              align = (:right, :center), offset = (-10, 0), color = INK, fontsize = 13)
        xlims!(ax; low = 0)
        Legend(fig[4, 1:2], [PolyElement(color = BODY), PolyElement(color = BLUE),
                             LineElement(color = INK, linestyle = :dash)],
               ["previous release (git HEAD)", "fused kernels (working tree)", "empty domain, same grid"];
               orientation = :horizontal)
        save_both(fig, stem)
    end
end
