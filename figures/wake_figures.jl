# Sphere wake (3D): the evidence figure (mid-plane vorticity frames, force histories,
# lift spectrum with the Strouhal number, resolution study) and the shedding animation.
# The input dictionary is built by figures/data_wake.py: evidence_data.

const JP = "Johnson & Patel (1999)"

"Symmetric colour limit: the 99th percentile of |omega|, rounded up to a nice value."
function vorticity_limit(frames)
    a = sort!(filter(isfinite, abs.(vec(frames))))
    isempty(a) && return 1.0
    v = a[clamp(round(Int, 0.99 * length(a)), 1, length(a))]
    step = exp10(floor(log10(v)))
    return ceil(v / step * 2) / 2 * step
end

"""
The exact body: a filled circle at its true centre and radius, drawn over the node
cells (solid nodes are NaN, shown in the neutral grey of zero vorticity), so the map
keeps its unsmoothed lattice cells but the body is not a staircase. `x` may be an
Observable (a moving body).
"""
body_outline!(ax, x, r) = poly!(ax, lift(xc -> Circle(Point2f(xc, 0), Float32(r)), x isa Observable ? x : Observable(x));
                                color = BODY, strokecolor = INK2, strokewidth = 1.2)

"Height / width of a map, so a row sized with it gives the colour bar the map's height."
map_aspect(x, y) = (last(y) - first(y)) / (last(x) - first(x))

plane_omega(p) = p == "xy" ? L"\omega_z D / U" : L"\omega_y D / U"
lateral_label(p) = p == "xy" ? L"y / D" : L"z / D"

"Short GPU name for titles (record environment gpu_name)."
gpu_short(name) = replace(String(name), r"^NVIDIA GeForce " => "", r" 6GB Laptop GPU$" => " Laptop")

"Run identity for titles: \"D = 48 nodes, float16s, NVIDIA L4\"."
function run_identity(e)
    parts = ["D = $(round(Int, e["diameter"])) nodes", String(e["storage"])]
    isempty(String(get(e, "gpu", ""))) || push!(parts, gpu_short(e["gpu"]))
    return join(parts, ", ")
end

"Insight title: shedding frequency and drag against Johnson & Patel, or a steady wake."
function wake_title(e)
    head = "Sphere wake, Re = $(round(Int, e["reynolds"])) ($(run_identity(e))): "
    cd = "mean drag coefficient $(sig(e["cd_mean"], 4))"
    isfinite(e["cd_ref"]) && (cd *= " vs $(sig(e["cd_ref"], 3)) from $JP DNS ($(signed_pct(e["cd_mean"], e["cd_ref"])))")
    e["shedding"] || return head * "steady wake (lift ripple r.m.s. $(sig(e["lift_rms"], 2))), " * cd
    st = "vortex shedding at St = $(sig(e["strouhal"], 3))"
    isfinite(e["st_ref"]) && (st *= " vs $(sig(e["st_ref"], 3))")
    return head * st * ", " * cd
end

"Deviation of `x` from `ref` as signed per cent text, e.g. \"+3.4 %\"."
function signed_pct(x, ref)
    dev = deviation(x, ref)
    return "$(dev >= 0 ? "+" : "")$(sig(dev, 2)) %"
end

"Subtitle sentence when the solver found a lift frequency that cannot be shedding."
function not_shedding_note(e)
    (e["shedding"] || !isfinite(e["solver_strouhal"])) && return ""
    return "\nThe lift's dominant frequency, St = $(sig(e["solver_strouhal"], 3)), is not shedding: Re ≤ $(round(Int, WAKE_PERIODIC_RE)) is the steady regime" *
           " and sphere shedding has 0.05 ≤ St ≤ 0.5 (e.g. sound ringing between inlet and outlet)."
end

const WAKE_PERIODIC_RE = 270.0  # same threshold as figures/data_wake.py: PERIODIC_RE

"Up to four vorticity frames in a 2 x 2 grid with one colour bar."
function wake_frames!(pos, e, lim)
    g = GridLayout(pos)
    k = unique(round.(Int, range(1, size(e["frames"], 1), length = min(4, size(e["frames"], 1)))))
    hm = nothing
    for (j, f) in enumerate(k)
        tf = sig(e["frame_time"][f], 4)
        ax = Axis(g[cld(j, 2), mod1(j, 2)]; aspect = DataAspect(), xgridvisible = false,
                  ygridvisible = false, xlabel = L"x / D", ylabel = lateral_label(e["plane"]),
                  title = L"t\,U/D = %$tf")
        hm = heatmap!(ax, e["x"], e["lateral"], e["frames"][f, :, :]; colormap = DIVERGING,
                      colorrange = (-lim, lim), nan_color = GRID)
        body_outline!(ax, 0.0, e["body_radius"])
    end
    Colorbar(g[:, 3], hm; label = plane_omega(e["plane"]))
end

"y-limits that show the second half of a history (the averaging window), not the start-up."
function settled_limits(t, y)
    late = y[t .>= t[1] + 0.5 * (t[end] - t[1])]
    lo, hi = extrema(late)
    pad = max(0.15 * (hi - lo), 1e-3 * max(abs(lo), abs(hi)), 1e-6)
    return (lo - pad, hi + pad)
end

"Centred running mean of `y` over `width` (same units as `t`); ends use what exists."
function running_mean(t, y, width)
    n = max(1, round(Int, width / ((t[end] - t[1]) / (length(t) - 1))))
    c = cumsum([0.0; y])
    h = n ÷ 2
    return [(c[min(i + h, length(y)) + 1] - c[max(i - h, 1)]) / (min(i + h, length(y)) - max(i - h, 1) + 1)
            for i in eachindex(y)]
end

"""
History of `y` with the averaging window (second half) shaded and a reference line.
Every sample is drawn thin and faint; the bold line is the running mean over 1 D/U,
which keeps the shedding cycle (period ~7 D/U) but removes sample-to-sample noise
(16-bit storage makes the force history noisy).
"""
function history_panel!(pos, t, y, ylabel, ref)
    title = (isfinite(ref) ? "dashed: $JP DNS, $(sig(ref, 4)); " : "") * "bold: mean over 1 D/U"
    ax = Axis(pos; xlabel = L"t\,U/D", ylabel, title, titlecolor = INK2, titlesize = 12,
              titlegap = 6)
    vspan!(ax, t[1] + 0.5 * (t[end] - t[1]), t[end]; color = BAND)
    lo, hi = settled_limits(t, y)
    if isfinite(ref)  # keep the reference line in view
        lo, hi = min(lo, ref - 0.05 * abs(ref)), max(hi, ref + 0.05 * abs(ref))
    end
    lines!(ax, t, y; color = (BLUE, 0.35), linewidth = 0.8)
    lines!(ax, t, running_mean(t, y, 1.0); color = BLUE, linewidth = 2.2)
    isfinite(ref) && hlines!(ax, [ref]; color = INK, linestyle = :dash, linewidth = 1.2)
    ylims!(ax, lo, hi)
    return ax
end

"""
Lift spectrum (second half) with the sphere's shedding range shaded. The measured
St is marked only when the run sheds; otherwise the spectrum shows what the ripple is.
"""
function spectrum_panel!(pos, e)
    ax = Axis(pos; xlabel = L"\mathrm{St} = f D / U", ylabel = "lift power, second half (normalised)",
              yscale = log10, title = "lift spectrum; shaded: sphere shedding range",
              titlesize = 13, titlecolor = INK2,
              yticks = (exp10.(-6:2:0), [L"10^{-6}", L"10^{-4}", L"10^{-2}", L"1"]))
    st, power = e["st_axis"], e["power"]
    if isempty(st)
        hidedecorations!(ax; label = false)
        text!(ax, 0.5, 0.5; space = :relative, text = "no lift fluctuation to analyse",
              align = (:center, :center), color = INK2, fontsize = 13)
        return ax
    end
    peak = st[argmax(power)]
    top = e["shedding"] ? max(0.5, 3 * e["strouhal"]) : max(0.6, 1.3 * peak)
    vspan!(ax, 0.05, 0.5; color = BAND)
    shown = st .<= top
    p = power ./ maximum(power[shown])  # normalised within the plotted band
    keep = shown .& (p .> 1e-8)
    lines!(ax, st[keep], p[keep]; color = BLUE, linewidth = 1.5)
    isfinite(e["st_ref"]) && vlines!(ax, [e["st_ref"]]; color = INK2, linestyle = :dash)
    if e["shedding"]
        text!(ax, e["strouhal"], 1.0; text = "St = $(sig(e["strouhal"], 3))", align = (:left, :top),
              offset = (8, 0), color = INK, fontsize = 13)
        isfinite(e["st_ref"]) && (ax.title = "dashed: $JP, St = $(sig(e["st_ref"], 3))")
    else
        text!(ax, 0.22, 0.97; space = :relative, align = (:left, :top), color = INK2, fontsize = 12,
              text = "no shedding: ripple only\n(lift r.m.s. $(sig(e["lift_rms"], 2)))")
    end
    limits!(ax, 0, top, 1e-7, 3)
    return ax
end

"""
One resolution-study panel: `y` against the sphere diameter, coloured by storage,
circles at the main inlet speed (joined for float32), squares at other speeds.
"""
function convergence_panel!(pos, c, key, ylabel, ref, u_main)
    ax = Axis(pos; xlabel = L"sphere diameter $D$ [nodes]", ylabel,
              xautolimitmargin = (0.15, 0.3), yautolimitmargin = (0.2, 0.2))  # room for labels
    d, y, u, storage = Float64.(c["diameter"]), Float64.(c[key]), Float64.(c["u_inlet"]), String.(c["storage"])
    if !any(isfinite, y)
        hidedecorations!(ax; label = false)
        text!(ax, 0.5, 0.5; space = :relative, text = "no shedding in these runs",
              align = (:center, :center), color = INK2, fontsize = 13)
        return ax
    end
    fit_overlay!(ax, c["fit"], key)
    main = findall(i -> storage[i] == "float32" && u[i] == u_main && isfinite(y[i]), eachindex(d))
    # Several runs at one D (other storage or inlet speed) are nudged sideways so none
    # hides another; D itself stays on the tick.
    xs = copy(d)
    step = 0.018 * (maximum(d) - minimum(d) + 1)
    for dd in unique(d)
        k = filter(i -> d[i] == dd && isfinite(y[i]), eachindex(d))
        others = filter(!in(main), k)
        for (j, i) in enumerate(others)
            xs[i] = dd + j * step
        end
    end
    length(main) > 1 && lines!(ax, xs[main], y[main]; color = BLUE, linewidth = 1.5)
    for i in findall(isfinite, y)
        scatter!(ax, [xs[i]], [y[i]]; color = storage_color(storage[i]), markersize = 13,
                 marker = u[i] == u_main ? :circle : :rect, strokecolor = SURFACE, strokewidth = 1.5)
    end
    if isfinite(ref)
        hlines!(ax, [ref]; color = INK2, linestyle = :dash, linewidth = 1.2)
        text!(ax, minimum(d), ref; text = JP, align = (:left, :bottom), offset = (0, 3),
              color = INK2, fontsize = 12)
        deviation_labels!(ax, d, xs, y, storage, u, u_main, ref)
    end
    ax.xticks = sort(unique(d))
    return ax
end

"""
The stored grid-convergence analysis (benchmarks/convergence_study.py) behind the
points: the range of published simulations (grey band), the grid-converged estimate
with its band (blue band, dotted at the value) and, when the estimate is a power-law
extrapolation, the fitted curve (blue dashed).
"""
function fit_overlay!(ax, fit, key)
    haskey(fit, key) || return
    f = fit[key]
    hspan!(ax, f["lit_lo"], f["lit_hi"]; color = (REF_BAND, 0.6))
    hspan!(ax, f["lo"], f["hi"]; color = (BLUE, 0.22))
    hlines!(ax, [f["value"]]; color = BLUE, linestyle = :dot, linewidth = 1.5)
    d = Float64.(f["curve_d"])
    isempty(d) || lines!(ax, d, Float64.(f["curve"]); color = BLUE, linestyle = :dash, linewidth = 1.5)
end

"Subtitle sentence on the grid-convergence fit and the literature range (empty: no fit)."
function fit_note(fit)
    haskey(fit, "cd_mean") || return ""
    cd, st = fit["cd_mean"], fit["strouhal"]
    d = Float64.(cd["curve_d"])
    band(f) = "$(sig(f["lo"], 4))–$(sig(f["hi"], 4))"
    cdtext = isempty(d) ? "drag shows no power-law order, estimate $(sig(cd["value"], 4)) (band $(band(cd)))" :
             "drag fitted as limit + a (1/D)^p over the $(fit["storage"]) shedding grids, D = $(round(Int, first(d)))–$(round(Int, last(d))) (dashed): " *
             "limit $(sig(cd["value"], 4)), p = $(sig(cd["p"], 2)), band $(band(cd)) over the fits that include the finest grid"
    sttext = isempty(Float64.(st["curve_d"])) ?
             "St shows no power-law order, estimate $(sig(st["value"], 3)) (band: the two finest grids)" :
             "St limit $(sig(st["value"], 3)) (band $(band(st)))"
    return "\nResolution panels: $cdtext.\n$sttext. Grey bands: published simulations at Re = 300, " *
           "drag $(sig(cd["lit_lo"], 3))–$(sig(cd["lit_hi"], 3)), St $(sig(st["lit_lo"], 3))–$(sig(st["lit_hi"], 3)) (results/sphere_wake/convergence.json)."
end

"""
The deviation from the reference, printed (the zoomed axis must not exaggerate it):
one label per D, to the right of its points; several runs at one D get one line each,
named by storage and inlet speed.
"""
function deviation_labels!(ax, d, xs, y, storage, u, u_main, ref)
    for dd in unique(d)
        k = filter(i -> d[i] == dd && isfinite(y[i]), eachindex(d))
        isempty(k) && continue
        sort!(k; by = i -> -y[i])
        name(i) = storage[i] * (u[i] == u_main ? "" : ", U = $(u[i])")
        text = length(k) == 1 ? signed_pct(y[k[1]], ref) :
               join(["$(name(i)): $(signed_pct(y[i], ref))" for i in k], "\n")
        text!(ax, maximum(xs[k]), sum(y[k]) / length(k); text, color = INK, fontsize = 12,
              align = (:left, :center), offset = (12, 0))
    end
end

"Storage / inlet-speed key of the resolution study (only what is present)."
function convergence_legend!(pos, c, u_main)
    storages = ordered(unique(String.(c["storage"])), STORAGE_ORDER)
    elems = Any[MarkerElement(marker = :circle, color = storage_color(s), markersize = 12) for s in storages]
    labels = Any[storage_label(s) for s in storages]
    others = sort(unique(filter(!=(u_main), Float64.(c["u_inlet"]))))
    for u in others
        push!(elems, MarkerElement(marker = :rect, color = INK2, markersize = 12))
        push!(labels, "U = $u (circles: U = $u_main)")
    end
    fit = c["fit"]
    if haskey(fit, "cd_mean")
        push!(elems, LineElement(color = BLUE, linestyle = :dash, linewidth = 1.5),
              PolyElement(color = (BLUE, 0.22)), PolyElement(color = (REF_BAND, 0.6)))
        push!(labels, "power-law fit ($(fit["storage"]) grids)", "grid-converged estimate and band (dotted: value)",
              "published simulations, Re = 300 (range)")
    end
    Legend(pos, elems, labels; orientation = :horizontal, nbanks = haskey(fit, "cd_mean") ? 2 : 1)
end

"""
Evidence for one sphere-wake set-up: mid-plane vorticity frames, C_D(t) and C_L(t),
the lift spectrum with St, and C_D and St against the grid size.
"""
function sphere_wake_evidence(stem, e)
    with_theme(lbm_theme()) do
        fig = Figure(size = (1500, e["has_frames"] ? 1760 : 900))
        storage = storage_label(e["storage"])
        titles!(fig, wake_title(e),
                "D3Q19, TRT, Bouzidi sphere, $storage storage, $(e["outlet"]) outlet, U = $(e["u_inlet"]); statistics over the second half of the record (shaded). " *
                "Maps: the mid-plane that contains the mean lift.\nForce axes are zoomed to the second half of the record, so read deviations from the printed per cent, not from distances on the axis." *
                not_shedding_note(e) * (e["shedding"] ? " St: strongest lift peak in the shedding band 0.05–0.5." : "") *
                fit_note(e["convergence"]["fit"]))
        row = 3
        if e["has_frames"]
            wake_frames!(fig[row, 1:3], e, vorticity_limit(e["frames"]))
            rowsize!(fig.layout, row, Fixed(700))  # the 9 D x 4 D maps fill the width
            row += 1
        end
        history_panel!(fig[row, 1:2], e["time"], e["cd"], L"$C_D$ (axis zoomed)", e["cd_ref"])
        history_panel!(fig[row, 3], e["time"], e["lift"], L"$C_L$ along the mean lift (zoomed)", e["cl_ref"])
        c = e["convergence"]
        u_main = Float64(e["u_inlet"])
        spectrum_panel!(fig[row + 1, 1], e)
        convergence_panel!(fig[row + 1, 2], c, "cd_mean", L"mean $C_D$ (axis zoomed)", e["cd_ref"], u_main)
        convergence_panel!(fig[row + 1, 3], c, "strouhal", L"\mathrm{St}", e["st_ref"], u_main)
        convergence_legend!(fig[row + 2, 2:3], c, u_main)
        e["has_frames"] && rowgap!(fig.layout, 3, 36)  # keep the C_D caption clear of the maps
        save_both(fig, stem)
    end
end

"""
Shedding animation (MP4 + GIF): mid-plane vorticity frame by frame above the lift
history, with the current time marked. Frames are the saved snapshots, not
interpolated, so the frame rate is low.
"""
function sphere_wake_animation(stem, e; framerate = 4)
    frames, times = e["frames"], Float64.(e["frame_time"])
    lim = vorticity_limit(frames)
    with_theme(lbm_theme()) do
        asp = map_aspect(e["x"], e["lateral"])
        fig = Figure(size = (1100, round(Int, 920 * asp) + 520))  # map row + lift row + titles
        k = Observable(1)
        plane = e["plane"] == "xy" ? "x–y" : "x–z"
        what = e["shedding"] ? "vortex shedding" : "steady wake, no shedding"
        titles!(fig, "Sphere wake, Re = $(round(Int, e["reynolds"])) ($(run_identity(e))), $what: vorticity in the $plane mid-plane",
                lift(i -> "t U/D = $(sig(times[i], 4))   (snapshot $i of $(length(times)), one every $(sig(diff(times)[1], 2)) D/U)", k))
        ax = Axis(fig[3, 1]; aspect = DataAspect(), xlabel = L"x / D", ylabel = lateral_label(e["plane"]),
                  xgridvisible = false, ygridvisible = false)
        hm = heatmap!(ax, e["x"], e["lateral"], lift(i -> frames[i, :, :], k);
                      colormap = DIVERGING, colorrange = (-lim, lim), nan_color = GRID)
        body_outline!(ax, 0.0, e["body_radius"])
        Colorbar(fig[3, 2], hm; label = plane_omega(e["plane"]))
        t, cl = Float64.(e["time"]), Float64.(e["lift"])
        window = t .>= max(t[1], times[1] - 3 * (times[end] - times[1] + 1))
        any(window) || (window = trues(length(t)))  # snapshots after the history: show it all
        axl = Axis(fig[4, 1]; xlabel = L"t\,U/D", ylabel = L"$C_L$ (along the mean lift)",
                   title = "faint: every sample; bold: mean over 1 D/U; dot: this snapshot",
                   titlecolor = INK2, titlesize = 12)
        smooth = running_mean(t, cl, 1.0)
        at(ti) = smooth[clamp(searchsortedfirst(t, ti), 1, length(t))]
        lines!(axl, t[window], cl[window]; color = (BLUE, 0.35), linewidth = 0.8)
        lines!(axl, t[window], smooth[window]; color = BLUE, linewidth = 2.2)
        scatter!(axl, lift(i -> [Point2f(times[i], at(times[i]))], k); color = INK,
                 markersize = 14, strokecolor = SURFACE, strokewidth = 1.5)
        rowsize!(fig.layout, 3, Aspect(1, asp))
        for ext in (".mp4", ".gif")
            record(fig, stem * ext, eachindex(times); framerate) do i
                k[] = i
            end
        end
    end
    return stem
end
