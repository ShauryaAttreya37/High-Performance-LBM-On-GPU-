# Validation summary: every gated quantity on one axis, as its deviation from the centre
# of the reference interval, so that cases with different units and magnitudes can be
# read together. Columns come from figures/data_validation.py.

"Deviation of `x` from the reference centre `mid`, in per cent."
deviation(x, mid) = 100 * (x / mid - 1)

"Status words for a row: inside the reference interval, else whether the gate passes."
function status_text(m, lo, hi, glo, ghi)
    lo <= m <= hi && return "inside reference"
    lo == hi && glo <= m <= ghi && return "within gate"
    return glo <= m <= ghi ? "outside reference, within gate" : "FAILS gate"
end

"One row: gate whisker, reference band (or tick for a point value), measured dot."
function validation_row!(ax, i, m, lo, hi, glo, ghi)
    mid = (lo + hi) / 2
    d = x -> deviation(x, mid)
    # Band first, then the gate whiskers on top of it, so neither hides the other.
    if hi > lo
        poly!(ax, Rect2f(d(lo), i - 0.22, d(hi) - d(lo), 0.44); color = REF_BAND)
    else
        linesegments!(ax, [Point2f(0, i - 0.32), Point2f(0, i + 0.32)]; color = INK, linewidth = 3.5)
    end
    rangebars!(ax, [i], [d(glo)], [d(ghi)]; direction = :x, color = INK, linewidth = 1.5,
               whiskerwidth = 16)
    inside = lo <= m <= hi || (lo == hi && glo <= m <= ghi)
    scatter!(ax, [d(m)], [i]; color = inside ? BLUE : ORANGE, markersize = 13,
             marker = inside ? :circle : :diamond, strokecolor = SURFACE, strokewidth = 1.5)
end

"""
Measured value (dot) against the reference interval (grey band; a black tick when the
reference is a single value) and the test's acceptance gate (whiskers), per quantity.
`v` holds the columns label, measured, ref_lo, ref_hi, gate_lo, gate_hi.
"""
function validation_summary(stem, v)
    labels = tex.(v["label"])
    m, lo, hi = Float64.(v["measured"]), Float64.(v["ref_lo"]), Float64.(v["ref_hi"])
    glo, ghi = Float64.(v["gate_lo"]), Float64.(v["gate_hi"])
    names = haskey(v, "reference_name") ? String.(v["reference_name"]) : fill("", length(m))
    n = length(labels)
    status = status_text.(m, lo, hi, glo, ghi)
    n_ref = count(==("inside reference"), status)
    n_int = count(hi .> lo)  # quantities with a reference interval (not a single value)
    n_gate = count(!=("FAILS gate"), status)
    with_theme(lbm_theme()) do
        fig = Figure(size = (1300, 250 + 76 * n))
        titles!(fig, "Validation: $n_ref of $n_int quantities inside their published reference interval; $n_gate of $n pass their test gate",
                "grey band: published reference interval (white tick: a single reference value, e.g. a drag correlation; its whiskers are a test tolerance, not a published interval);\nwhiskers: acceptance gate in tests/validation; dot: measured (diamond: outside the reference). Each row names its reference on the right.";
                cols = 1:2)
        ax = Axis(fig[3, 1]; yticks = (1:n, labels), yreversed = true, ygridvisible = false,
                  xlabel = "deviation from the reference centre [%]",
                  xautolimitmargin = (0.08, 0.08), limits = (nothing, (0.4, n + 0.6)))
        vlines!(ax, [0]; color = GRID, linewidth = 1)
        for i in 1:n
            validation_row!(ax, i, m[i], lo[i], hi[i], glo[i], ghi[i])
        end
        notes = Axis(fig[3, 2]; yreversed = true, limits = (0, 1, 0.4, n + 0.6))
        hidedecorations!(notes)
        hidespines!(notes)
        text!(notes, fill(0.0, n), 1:n; color = INK2, fontsize = 13, align = (:left, :center),
              text = ["$(sig(m[i], 4))  vs  $(ref_text(lo[i], hi[i]))\n$(names[i])\n$(status[i])" for i in 1:n])
        colsize!(fig.layout, 2, Fixed(330))
        save_both(fig, stem)
    end
end

ref_text(lo, hi) = lo == hi ? sig(lo, 4) : "[$(sig(lo, 4)), $(sig(hi, 4))]"
