# The small 2D validation cases (formerly matplotlib in src/lbm/cases): Taylor-Green
# convergence, lid-driven cavity against Ghia et al. (1982), Poiseuille profiles.
# Inputs: the npz written by each case's `--plot` option (keys in each module).

"Taylor-Green vortex: L2 velocity error against N with a second-order guide."
function taylor_green_convergence(stem, d)
    n, err = Float64.(d["n"]), Float64.(d["l2_error"])
    order = length(n) > 1 ? log(err[end - 1] / err[end]) / log(n[end] / n[end - 1]) : NaN
    with_theme(lbm_theme()) do
        fig = Figure(size = (760, 560))
        titles!(fig, "Taylor–Green vortex: observed order $(sig(order, 3)) on the finest pair (2 expected)",
                "$(uppercase(String(d["collision"]))), τ = $(d["tau"]), diffusive scaling (U ∝ 1/N, steps ∝ N²), backend $(d["backend"])")
        ax = loglog_axis(fig[3, 1]; xlabel = L"grid size $N$ ($N^2$ nodes)",
                         ylabel = L"relative $L_2$ velocity error", xticks = Int.(n),
                         yticks = ERROR_TICKS)
        scatterlines!(ax, n, err; color = BLUE, markersize = 13, linewidth = 2.5,
                      strokecolor = SURFACE, strokewidth = 1.5)
        slope_guide!(ax, n, err[1], 2, L"\propto N^{-2}")
        save_both(fig, stem)
    end
end

"One centreline panel: LBM line against Ghia's points."
function centreline!(pos, s, v, gs, gv, xlabel, ylabel, title)
    ax = Axis(pos; xlabel, ylabel, title)
    lines!(ax, s, v; color = BLUE, linewidth = 2.5, label = "LBM")
    scatter!(ax, gs, gv; color = SURFACE, strokecolor = INK, strokewidth = 1.8, markersize = 10,
             label = "Ghia et al. (1982)")
    return ax
end

"Lid-driven cavity: centreline velocities against Ghia et al., and the vorticity."
function cavity_figure(stem, d)
    re, n = round(Int, d["reynolds"]), round(Int, d["n"])
    w = Float64.(d["vorticity"])           # (x, y) after the transpose in Python
    lim = vorticity_limit(w)
    with_theme(lbm_theme()) do
        fig = Figure(size = (1500, 560))
        titles!(fig, "Lid-driven cavity, Re = $re, $n × $n nodes: centrelines against Ghia et al. (1982)",
                "u on the vertical centreline x = L/2, v on the horizontal centreline y = L/2; lid moves in +x at speed U")
        ax1 = centreline!(fig[3, 1], d["u"], d["y"], d["ghia_u"], d["ghia_y"], L"u / U", L"y / L",
                          L"$u$ on $x = L/2$")
        ax2 = centreline!(fig[3, 2], d["x"], d["v"], d["ghia_x"], d["ghia_v"], L"x / L", L"v / U",
                          L"$v$ on $y = L/2$")
        axislegend(ax2; position = :lb)
        ax3 = Axis(fig[3, 3]; aspect = DataAspect(), xlabel = L"x / L", ylabel = L"y / L",
                   title = "vorticity", xgridvisible = false, ygridvisible = false)
        c = ((1:size(w, 1)) .- 0.5) ./ size(w, 1)
        hm = heatmap!(ax3, c, c, w; colormap = DIVERGING, colorrange = (-lim, lim))
        Colorbar(fig[3, 4], hm; label = L"\omega L / U")
        save_both(fig, stem)
    end
end

const COLLISION_STYLE = Dict("bgk" => (ORANGE, :rect), "trt" => (BLUE, :circle))

"Poiseuille flow: normalised profiles and the pointwise error, BGK against TRT per tau."
function poiseuille_figure(stem, d)
    y, u, ue = Float64.(d["y"]), Float64.(d["u"]), Float64.(d["u_exact"])
    collision, tau = String.(d["collision"]), Float64.(d["tau"])
    l2 = Float64.(d["l2_error"])
    worst = Dict(c => maximum(l2[collision .== c]) for c in unique(collision))
    with_theme(lbm_theme()) do
        fig = Figure(size = (1300, 600))
        titles!(fig, "Poiseuille flow: TRT puts the wall exactly halfway (L2 error ≤ $(sig(get(worst, "trt", NaN), 2))), BGK slips with τ (≤ $(sig(get(worst, "bgk", NaN), 2)))",
                "channel width H = $(length(y)) nodes, body-force driven; exact solution u = 4 u_max y (H − y) / H²")
        ax1 = Axis(fig[3, 1]; xlabel = L"u / u_{\max}", ylabel = L"y / H", title = "profiles")
        H = length(y)
        lines!(ax1, ue[1, :] ./ maximum(ue[1, :]), y ./ H; color = INK2, linewidth = 2, label = "exact")
        ax2 = Axis(fig[3, 2]; xlabel = L"y / H", ylabel = L"|u - u_{\mathrm{exact}}| / u_{\max}",
                   yscale = log10, title = "pointwise error (floored at 10⁻¹⁶)",
                   yticks = decade_ticks(-16:2:0))
        for k in eachindex(tau)
            color, marker = COLLISION_STYLE[collision[k]]
            name = "$(uppercase(collision[k])), τ = $(tau[k])"
            taus = sort(unique(tau))  # darker = smaller tau, same colour per operator
            alpha = 1.0 - 0.6 * (findfirst(==(tau[k]), taus) - 1) / max(1, length(taus) - 1)
            scatter!(ax1, u[k, :] ./ maximum(ue[k, :]), y ./ H; color = (color, alpha), marker,
                     markersize = 8, label = name)
            e = max.(abs.(u[k, :] .- ue[k, :]) ./ maximum(ue[k, :]), 1e-16)
            scatterlines!(ax2, y ./ H, e; color = (color, alpha), marker, markersize = 7,
                          linewidth = 1.2)
        end
        Legend(fig[3, 3], ax1; framevisible = false)
        save_both(fig, stem)
    end
end
