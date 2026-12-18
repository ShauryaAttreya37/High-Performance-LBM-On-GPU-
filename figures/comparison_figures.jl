# Paired comparisons on the same cases: 16-bit population storage against float32,
# and the collision models (BGK, TRT, regularized). Accuracy is shown twice: the
# absolute metric (log scale, lower is better) and each variant's ratio to the
# baseline on the same case. Stability (3D Taylor-Green, where models can blow up)
# gets its own panels: energy histories that end in a "diverged" marker.
# Inputs: figures/data_misc.py (long_table) and figures/data_collision.py.

const MODEL_ORDER = ["bgk", "trt", "regularized"]
const MODEL_COLOR = Dict("trt" => BLUE, "regularized" => ORANGE, "bgk" => AQUA)
const MODEL_LABEL = Dict("trt" => "TRT", "regularized" => "regularized", "bgk" => "BGK")
model_color(m) = get(MODEL_COLOR, m, INK2)
model_label(m) = get(MODEL_LABEL, m, m)

"Row labels: the case, and below it the metric."
row_labels(cases, metrics) = ["$c\n$m" for (c, m) in zip(cases, metrics)]

"""
Row labels as a column of their own (right-aligned text), so that no axis carries wide
tick labels and the title can start at the figure's left edge. Returns the width [px].
"""
function label_column!(pos, labels)
    n = length(labels)
    ax = Axis(pos; yreversed = true, limits = (0, 1, 0.4, n + 0.6))
    hidedecorations!(ax)
    hidespines!(ax)
    text!(ax, fill(1.0, n), 1:n; text = labels, align = (:right, :center), color = INK2,
          fontsize = 13, justification = :right)
    longest = maximum(length(line) for l in labels for line in split(l, '\n'))
    return clamp(7.0 * longest, 120, 560)
end

"Dots of `values[row, group]` on a log axis; rows top to bottom (labels: `label_column!`)."
function absolute_dots!(pos, n, groups, values, color, label; xlabel)
    v = filter(x -> isfinite(x) && x > 0, values)
    ax = Axis(pos; yticks = 1:n, yticklabelsvisible = false, yticksvisible = false,
              yreversed = true, ygridvisible = false, xlabel, xscale = log10,
              xticks = log_ticks(minimum(v) / 1.5, maximum(v) * 1.5),
              limits = (nothing, (0.4, n + 0.6)), xautolimitmargin = (0.1, 0.1))
    for (j, g) in enumerate(groups)
        ok = findall(v -> isfinite(v) && v > 0, values[:, j])
        scatter!(ax, values[ok, j], ok; color = color(g), markersize = 14, strokecolor = SURFACE,
                 strokewidth = 1.5, label = label(g))
    end
    return ax
end

"""
Each group's value over the baseline's on the same row (baseline = 1, dashed). Log
axis when the ratios span more than 10x. Row labels are hidden (they sit on the
neighbouring absolute panel).
"""
function ratio_dots!(pos, n, groups, values, baseline, color, label)
    b = something(findfirst(==(baseline), groups), 1)
    ratio = values ./ values[:, b]
    r = filter(x -> isfinite(x) && x > 0, ratio)
    wide = !isempty(r) && maximum(r) / minimum(r) > 10
    ticks = wide ? log_ticks(minimum(r) / 1.5, maximum(r) * 1.5) : Makie.automatic
    ax = Axis(pos; yreversed = true, ygridvisible = false, yticklabelsvisible = false,
              yticksvisible = false, xlabel = "ratio to $(label(groups[b])) on the same case",
              xscale = wide ? log10 : identity, xticks = ticks,
              limits = (nothing, (0.4, n + 0.6)), xautolimitmargin = (0.15, 0.15))
    vlines!(ax, [1.0]; color = INK2, linestyle = :dash, linewidth = 1)
    for (j, g) in enumerate(groups)
        j == b && continue
        ok = findall(x -> isfinite(x) && x > 0, ratio[:, j])
        scatter!(ax, ratio[ok, j], ok; color = color(g), markersize = 14, strokecolor = SURFACE,
                 strokewidth = 1.5)
    end
    return ax
end

"Largest ratio of a group's value to the baseline group's, per row (NaN if absent)."
function row_worst(values, groups, baseline)
    b = findfirst(==(baseline), groups)
    b === nothing && return fill(NaN, size(values, 1))
    others = setdiff(eachindex(groups), b)
    worst(i) = (r = filter(isfinite, values[i, others] ./ values[i, b]); isempty(r) ? NaN : maximum(r))
    return [worst(i) for i in axes(values, 1)]
end

"Insight title for 16-bit storage: on how many cases it matches float32, and the worst case."
function precision_title(cases, storages, values)
    worst = row_worst(values, storages, "float32")
    ok = findall(isfinite, worst)
    isempty(ok) && return "16-bit storage against float32"
    good = filter(i -> worst[i] <= 1.5, ok)
    head = "16-bit storage matches float32 on $(length(good)) of $(length(ok)) cases" *
           (isempty(good) ? "" : " (within $(sig(maximum(worst[good]), 2))×)")
    w = ok[argmax(worst[ok])]
    worst[w] <= 1.5 && return head
    b = findfirst(==("float32"), storages)
    return head * "; worst: $(cases[w]), $(sig(maximum(filter(isfinite, values[w, :])), 2)) vs $(sig(values[w, b], 2)) ($(sig(worst[w], 2))× float32)"
end

"""
Accuracy with 16-bit population storage against float32 on the same cases.
`values[i, j]`: metric of row i (case, metric) with storage `storages[j]` (lower is better).
"""
function precision_accuracy(stem, cases, metrics, storages, values)
    storages, cases = String.(storages), String.(cases)
    n = length(cases)
    with_theme(lbm_theme()) do
        fig = Figure(size = (1500, 300 + 70 * n))
        sub = "Same grid, collision and backend; only the stored populations change (arithmetic stays float32). Every metric is an error: lower is better."
        any(c -> occursin("Poiseuille", c), cases) &&
            (sub *= "\nPoiseuille's 16-bit error grows with H²/ν; likely cause: near steady state the per-step updates are smaller than the 16-bit rounding step.")
        titles!(fig, precision_title(cases, storages, values), sub)
        w = label_column!(fig[3, 1], row_labels(cases, String.(metrics)))
        absolute_dots!(fig[3, 2], n, storages, values, storage_color, storage_label;
                       xlabel = "error (log scale)")
        ratio_dots!(fig[3, 3], n, storages, values, "float32", storage_color, storage_label)
        colsize!(fig.layout, 1, Fixed(w))
        colsize!(fig.layout, 3, Relative(0.25))
        Legend(fig[4, 2:3], [MarkerElement(marker = :circle, color = storage_color(s), markersize = 12)
                             for s in storages], storage_label.(storages); orientation = :horizontal)
        save_both(fig, stem)
    end
end

# ---------------------------------------------------------------- collision models

"E/E0 against t/t_c per model; a diverged run ends in a cross with its step printed."
function stability_panel!(pos, c)
    ax = Axis(pos; title = tex(String(c["case"])), xlabel = L"t / t_c",
              ylabel = L"kinetic energy $E / E_0$")
    vlines!(ax, [5, 10, 20]; color = GRID, linestyle = :dot)
    for m in String.(c["models"])
        k = c["curves"][m]
        t, e = Float64.(k["t"]), Float64.(k["e"])
        lines!(ax, t, e; color = model_color(m), linewidth = 2.5, label = model_label(m))
        isfinite(k["diverged_at"]) || continue
        scatter!(ax, [t[end]], [e[end]]; marker = :xcross, markersize = 18, color = model_color(m),
                 strokecolor = SURFACE, strokewidth = 1)
        text!(ax, t[end], e[end]; text = "$(model_label(m)) diverged\nat step $(round(Int, k["diverged_at"])), after $(sig(k["diverged_tc"], 2)) convective times",
              align = (:left, :center), offset = (12, 0), color = INK, fontsize = 12)
    end
    return ax
end

"Title: who survives the stability cases (higher is better) and the accuracy ratio (lower is better)."
function collision_title(stability, acc_groups, acc_values)
    survivors, failed, t_fail = Set{String}(), Set{String}(), Float64[]
    for c in stability, m in String.(c["models"])
        k = c["curves"][m]
        isfinite(k["diverged_at"]) ? (push!(failed, m); push!(t_fail, k["diverged_tc"])) : push!(survivors, m)
    end
    always = sort([model_label(m) for m in setdiff(survivors, failed)])
    parts = String[]
    if !isempty(stability) && !isempty(always)
        push!(parts, "$(join(always, ", ")) finishes every 3D Taylor–Green run" *
                     (isempty(failed) ? "" : "; $(join(sort(model_label.(collect(failed))), " and ")) diverge after $(span(t_fail)) convective times"))
    end
    b, r = findfirst(==("trt"), acc_groups), findfirst(==("regularized"), acc_groups)
    if b !== nothing && r !== nothing
        ratio = filter(isfinite, acc_values[:, r] ./ acc_values[:, b])
        isempty(ratio) || push!(parts, "on stable cases the regularized error is $(span(ratio; d = 2))× TRT's")
    end
    return "Collision models: " * (isempty(parts) ? "BGK, TRT and regularized" : join(parts, "; "))
end

"""
Collision-model comparison: stability panels (E/E0 histories of the 3D Taylor-Green
runs, higher survival is better) above accuracy on the stable cases (absolute error and
ratio to TRT, lower is better). `stability` is `data_collision.stability_cases`, `acc`
is `data_collision.accuracy_table`.
"""
function collision_comparison(stem, stability, acc)
    groups, values = String.(acc["groups"]), acc["values"]
    cases, n, ns = String.(acc["cases"]), length(acc["cases"]), length(stability)
    with_theme(lbm_theme()) do
        fig = Figure(size = (1500, (ns > 0 ? 620 : 260) + 80 * n))
        accuracy = "accuracy on cases where every model runs to the end; every metric is an error, lower is better."
        titles!(fig, collision_title(stability, groups, values), ns == 0 ? uppercasefirst(accuracy) :
                "Top: stability, 3D Taylor–Green vortex at Re 1600 (dotted: 5, 10 and 20 convective times t_c); a cross marks divergence. Bottom: " * accuracy)
        row = 3
        if ns > 0
            top = GridLayout(fig[row, 1:3])
            for (i, c) in enumerate(stability)
                stability_panel!(top[1, i], c)
            end
            row += 1
        end
        w = label_column!(fig[row, 1], row_labels(cases, String.(acc["metrics"])))
        absolute_dots!(fig[row, 2], n, groups, values, model_color, model_label;
                       xlabel = "error (log scale)")
        ratio_dots!(fig[row, 3], n, groups, values, "trt", model_color, model_label)
        colsize!(fig.layout, 1, Fixed(w))
        colsize!(fig.layout, 3, Relative(0.25))
        models = ordered(unique([groups; [String(m) for c in stability for m in c["models"]]]), MODEL_ORDER)
        Legend(fig[row + 1, 1:3], [MarkerElement(marker = :circle, color = model_color(m), markersize = 12) for m in models],
               model_label.(models); orientation = :horizontal)
        save_both(fig, stem)
    end
end
