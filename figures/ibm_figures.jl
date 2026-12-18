# Immersed boundary, moving body: a cylinder oscillating in-line in fluid at rest
# (Dütsch et al. 1998, Re = 100, KC = 5). In-line force against the published values,
# and an animation of the vorticity around the moving cylinder. Input keys are listed
# in figures/data_ibm.py.

const PHASE_BIN = 5.0
"Periods (from the end of the record) folded into the phase average."
const FOLD_PERIODS = 3

"Phase (degrees, 0-360) and the phase-averaged force over the last `FOLD_PERIODS` periods."
function phase_average(t, f)
    last = findall(>=(t[end] - min(FOLD_PERIODS, floor(t[end]))), t)
    phase = 360 .* mod.(t[last], 1)
    centres = collect(PHASE_BIN / 2:PHASE_BIN:360)
    mean_f = [begin
                  k = findall(p -> abs(p - c) <= PHASE_BIN / 2, phase)
                  isempty(k) ? NaN : sum(f[last[k]]) / length(k)
              end for c in centres]
    return centres, mean_f
end

"Periodic linear interpolation of (phase, value) at `query` phases (degrees)."
function periodic_interp(phase, value, query)
    p = [phase .- 360; phase; phase .+ 360]
    v = [value; value; value]
    return [begin
                j = clamp(searchsortedlast(p, q), 1, length(p) - 1)
                w = (q - p[j]) / (p[j + 1] - p[j])
                (1 - w) * v[j] + w * v[j + 1]
            end for q in query]
end

"Last periods of the record, one thin line each, against phase."
function folded_periods!(ax, t, f)
    for n in max(0, floor(Int, t[end]) - FOLD_PERIODS):(floor(Int, t[end]) - 1)
        k = findall(x -> n <= x < n + 1, t)
        isempty(k) || lines!(ax, 360 .* (t[k] .- n), f[k]; color = (BLUE, 0.45), linewidth = 1,
                             label = n == floor(Int, t[end]) - 1 ? "IBM, single periods" : nothing)
    end
end

"""
In-line force of the oscillating cylinder: the whole history (left) and the last
periods folded onto one phase axis with their average, against the reference (right).
"""
function oscillating_cylinder_force(stem, d)
    t, f = Float64.(d["time_periods"]), Float64.(d["cx"])
    rp, rf = Float64.(d["reference_phase_deg"]), Float64.(d["reference_cx"])
    phase, mean_f = phase_average(t, f)
    ok = isfinite.(mean_f)
    diff = periodic_interp(phase[ok], mean_f[ok], rp) .- rf
    rel = 100 * sqrt(sum(abs2, diff) / sum(abs2, rf))  # r.m.s. difference / r.m.s. reference
    label = tex(d["reference_label"])
    with_theme(lbm_theme()) do
        fig = Figure(size = (1400, 560))
        titles!(fig, "Oscillating cylinder (IBM), Re = $(round(Int, d["reynolds"])), KC = $(sig(d["kc"], 2)): in-line force differs from the reference by $(sig(rel, 2)) % r.m.s.",
                "D = $(round(Int, d["diameter"])) nodes; motion x(t) = x₀ − A sin(2π t/T) (Dütsch's time); r.m.s. of (phase average − reference) / r.m.s. of the reference.")
        ax1 = Axis(fig[3, 1]; xlabel = L"t / T", ylabel = L"C_x = F_x / (\frac{1}{2} \rho U_m^2 D)",
                   title = "whole record")
        vspan!(ax1, t[end] - min(FOLD_PERIODS, floor(t[end])), t[end]; color = BAND)  # folded part
        lines!(ax1, t, f; color = BLUE, linewidth = 1.2)
        ax2 = Axis(fig[3, 2]; xlabel = L"phase $2\pi t / T$ [degrees]", ylabel = L"C_x",
                   xticks = 0:90:360, title = "last $(FOLD_PERIODS) periods, phase-averaged")
        folded_periods!(ax2, t, f)
        lines!(ax2, phase[ok], mean_f[ok]; color = BLUE, linewidth = 2.5, label = "IBM, phase average")
        if length(rp) > 40  # a reference curve (e.g. a Morison fit) rather than digitised points
            lines!(ax2, rp, rf; color = INK, linestyle = :dash, linewidth = 2, label = label)
        else
            scatter!(ax2, rp, rf; color = SURFACE, strokecolor = INK, strokewidth = 1.8,
                     markersize = 11, label = label)
        end
        Legend(fig[4, 1:2], ax2; orientation = :horizontal)
        colsize!(fig.layout, 2, Relative(0.45))
        save_both(fig, stem)
    end
end

"""
Animation (MP4 + GIF) of the vorticity around the oscillating cylinder, with the
in-line force and the current time marked below.
"""
function oscillating_cylinder_animation(stem, d; framerate = 4)
    frames, times = d["omega"], Float64.(d["frame_time_periods"])
    body, lim = Float64.(d["body_x_d"]), vorticity_limit(frames)
    t, f = Float64.(d["time_periods"]), Float64.(d["cx"])
    fk = [f[clamp(searchsortedfirst(t, q), 1, length(t))] for q in times]  # force at each frame
    with_theme(lbm_theme()) do
        asp = map_aspect(d["x_d"], d["y_d"])
        fig = Figure(size = (1000, round(Int, 820 * asp) + 520))  # map row + force row + titles
        k = Observable(1)
        titles!(fig, "Cylinder oscillating in fluid at rest (IBM), Re = $(round(Int, d["reynolds"])), KC = $(sig(d["kc"], 2))",
                lift(i -> "t / T = $(sig(times[i], 4))", k))
        ax = Axis(fig[3, 1]; aspect = DataAspect(), xlabel = L"x / D", ylabel = L"y / D",
                  xgridvisible = false, ygridvisible = false)
        hm = heatmap!(ax, d["x_d"], d["y_d"], lift(i -> frames[i, :, :], k);
                      colormap = DIVERGING, colorrange = (-lim, lim))
        body_outline!(ax, lift(i -> body[i], k), 0.5)  # exact cylinder, moving with the body
        Colorbar(fig[3, 2], hm; label = L"\omega D / U_m")
        axf = Axis(fig[4, 1]; xlabel = L"t / T", ylabel = L"C_x")
        window = t .>= times[1] - 2
        lines!(axf, t[window], f[window]; color = BLUE, linewidth = 1.5)
        scatter!(axf, lift(i -> [Point2f(times[i], fk[i])], k); color = INK, markersize = 14,
                 strokecolor = SURFACE, strokewidth = 1.5)
        rowsize!(fig.layout, 3, Aspect(1, asp))
        for ext in (".mp4", ".gif")
            record(fig, stem * ext, eachindex(times); framerate) do i
                k[] = i
            end
        end
    end
    return stem
end
