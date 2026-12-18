try; import KaimonSlate; catch; error("This is a Kaimon Slate notebook — running it as plain Julia needs the KaimonSlate runtime in this environment. Add it with `import Pkg; Pkg.add(\"KaimonSlate\")`, or open it in Kaimon Slate."); end; KaimonSlate.standalone!(@__MODULE__; dir=@__DIR__)

#%% md id=title title home
@md"""
# A GPU fluid simulator, explained
## How a laptop graphics card simulates flowing fluid at the speed limit of its own memory
"""

#%% md id=abstract abstract
@md"""
This project is a lattice Boltzmann fluid solver for 2D and 3D flow, written in Python and CUDA C++. On a laptop RTX 3050 it performs about 2,130 million lattice updates per second, roughly 98.5 % of what the card's memory can deliver, and about 4,070 million when it stores its data in 16 bits. Its results are checked against exact solutions and published benchmarks, up to a 3D sphere wake at Reynolds number 300 whose drag converges with the grid into the range of published simulations. This page explains the physics, the GPU engineering, the evidence and the limits. The charts are live: hover for values, click a legend entry to hide a curve, and move the sliders where they appear.
"""

#%% code id=helpers hidecode
using Base64

figure_html(bytes, alt, caption) = HTML("""
<figure style="margin:1.2rem 0">
  <img src="data:image/png;base64,$(base64encode(bytes))" alt="$alt" style="width:100%;height:auto;border-radius:6px;display:block">
  <figcaption style="font-size:.9em;opacity:.8;margin-top:.5rem">$caption</figcaption>
</figure>""")

gif_html(bytes, alt, caption; maxwidth = 640) = HTML("""
<figure style="margin:1.2rem auto;max-width:$(maxwidth)px">
  <img src="data:image/gif;base64,$(base64encode(bytes))" alt="$alt" style="width:100%;height:auto;border-radius:6px;display:block">
  <figcaption style="font-size:.9em;opacity:.8;margin-top:.5rem">$caption</figcaption>
</figure>""")

# Comma-separated text to a column-name => strings table.
function read_table(text)
    lines = split(strip(text), '\n')
    header = split(strip(lines[1]), ',')
    rows = [split(strip(line), ',') for line in lines[2:end]]
    Dict(String(name) => [row[i] for row in rows] for (i, name) in enumerate(header))
end
numbers(column) = parse.(Float64, column)

# One colour per entity everywhere on the page, checked for colour-blind separation on this background.
COLOR_A, COLOR_B, COLOR_C, COLOR_GUIDE = "#3987e5", "#d95926", "#199e70", "#8b90a3"

chart_tools = (right = 8, top = 0, feature = (
    dataView = (readOnly = true, title = "Data"),
    restore = (title = "Reset"),
    saveAsImage = (title = "Save"),
))

curve(x, y, name, color; symbol = :circle, kw...) = series(:line, x, y; name, symbol, symbolSize = 9,
    itemStyle = (color = color,), lineStyle = (color = color, width = 2), kw...)

# A straight guide on log-log axes, passing through (x[end], y_end), of the given convergence order.
guide(x, y_end, order, name) = series(:line, x, [y_end * (x[end] / xi)^order for xi in x]; name,
    symbol = :none, itemStyle = (color = COLOR_GUIDE,),
    lineStyle = (color = COLOR_GUIDE, width = 1.5, type = :dashed), tooltip = (show = false,))

# The x axis is base 2 because these grids double in size.
loglog_chart(title, xname, yname, xrange, parts...; height = 360) = echart(parts...;
    title = (text = title, textStyle = (fontSize = 14,)),
    legend = (type = :scroll, top = 26, left = 0, right = 8),
    grid = (left = 16, right = 28, top = 88, bottom = 44, containLabel = true),
    xAxis = (type = :log, logBase = 2, min = xrange[1], max = xrange[2], name = xname, nameLocation = :middle, nameGap = 30),
    yAxis = (type = :log, name = yname, nameLocation = :end, nameTextStyle = (align = :left,)),
    tooltip = (trigger = :item,), toolbox = chart_tools, height = height)

nothing;

#%% code id=hero hidecode
HTML("""
<style>
  /* Keep wide code and equations inside the page on phones; they scroll on their own. */
  article pre { overflow-x: auto; max-width: 100%; }
  article .katex-display { overflow-x: auto; overflow-y: hidden; max-width: 100%; }
</style>
<figure style="margin:1rem auto;max-width:520px">
  <video autoplay loop muted playsinline controls style="width:100%;height:auto;border-radius:6px;display:block"
         aria-label="Looping animation of vortices shedding behind a cylinder">
    <source src="data:video/mp4;base64,$(base64encode(@asset bytes "assets/wake_loop.mp4"))" type="video/mp4">
  </video>
  <figcaption style="font-size:.9em;opacity:.8;margin-top:.5rem">Output from this solver: a Schäfer–Turek benchmark cylinder at Reynolds number 100. Red and blue show fluid spinning in opposite directions.</figcaption>
</figure>""")

#%% md id=glance
@md"""
## The project at a glance

| Result | Value | Compared with |
|---|---|---|
| 2D speed | about 2,130 million updates/s | about 2,170 million/s, the memory limit |
| 3D speed | about 1,000 million updates/s | about 1,030 million/s, the memory limit |
| Speedup from a fused kernel | 37× | the same algorithm as ordinary GPU array code |
| Cylinder shedding frequency | St = 0.302 | published interval 0.295–0.305 |
| Accuracy as the grid gets finer | error falls by 4× per doubling | second order, as theory predicts |
| GPU vs CPU reference | agree to about 1e-17 in float64 | independent NumPy implementation |
| 2D speed, 16-bit storage | about 4,070 million updates/s | 1.9× float32 on the same card |
| Sphere wake, Re = 300, drag | drag coefficient 0.670 after grid convergence | published simulations 0.655–0.683 |
| Oscillating cylinder, moving body | drag coefficient 2.064 | 2.09 (Dütsch et al. 1998) |
| A second GPU, NVIDIA L4 | 1.5× faster | its memory is 1.54× faster |

The last four rows are new since the first version of this page; the section *What's new: getting ready for moving bodies* explains them.
"""

#%% md id=why
@md"""
## Why simulate fluid this way?

Air and water are described by the Navier–Stokes equations. Most classic solvers treat water or slow air as incompressible, so a push anywhere is felt everywhere at once. Each time step then needs a pressure equation solved across the whole domain, and every part of the grid has to communicate with every other part. Graphics cards are poor at that kind of global work.

The lattice Boltzmann method (LBM) takes a different route. Rather than tracking velocity and pressure directly, it tracks groups of fictional particles moving on a grid. Each grid point only needs data from its immediate neighbours, so thousands of GPU threads can update the grid independently.

The trade-off is that LBM is slightly compressible. Its pressure comes directly from density, which removes the global solve, but this adds an error that grows with the square of the Mach number. That error turns up later on this page.
"""

#%% md id=lattice_intro
@md raw"""
## The physics in four ideas

### 1. Fluid as populations on a lattice

Each grid point stores a set of numbers $f_i$, called populations. Each one is the amount of fluid moving in one allowed direction $\mathbf{c}_i$. In 2D the solver uses D2Q9, meaning two dimensions and nine directions: one at rest, four along the axes and four diagonal. In 3D it uses D3Q19, with nineteen directions.
"""

#%% code id=lattice_svg hidecode
let
    arrows = [(1, 0, "c₁"), (0, -1, "c₂"), (-1, 0, "c₃"), (0, 1, "c₄"), (1, -1, "c₅"), (-1, -1, "c₆"), (-1, 1, "c₇"), (1, 1, "c₈")]
    parts = String[]
    for (dx, dy, label) in arrows
        color = abs(dx) + abs(dy) == 1 ? "#3987e5" : "#d95926"
        x, y = 130 + 85dx, 130 + 85dy
        lx, ly = 130 + 108dx, 136 + 108dy
        push!(parts, """<line x1="130" y1="130" x2="$x" y2="$y" stroke="$color" stroke-width="3" marker-end="url(#head)"/>""")
        push!(parts, """<text x="$lx" y="$ly" text-anchor="middle" font-size="15" fill="currentColor">$label</text>""")
    end
    HTML("""
    <figure style="margin:1rem auto;max-width:300px">
      <svg viewBox="0 0 260 260" role="img" aria-label="Nine D2Q9 directions: rest, four axis directions and four diagonals" style="width:100%;height:auto">
        <defs><marker id="head" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="context-stroke"/></marker></defs>
        $(join(parts))
        <circle cx="130" cy="130" r="9" fill="currentColor"/>
        <text x="150" y="125" font-size="15" fill="currentColor">c₀</text>
      </svg>
      <figcaption style="font-size:.9em;opacity:.8;text-align:center">D2Q9: rest (weight 4/9), axis directions in blue (1/9 each), diagonals in orange (1/36 each).</figcaption>
    </figure>""")
end

#%% md id=moments
@md raw"""
The ordinary fluid properties are just sums over these populations:

$$\rho = \sum_i f_i, \qquad \rho\,\mathbf{u} = \sum_i \mathbf{c}_i f_i$$

### 2. Streaming: particles move

In each time step, every population moves one grid point along its direction.

$$f_i(\mathbf{x} + \mathbf{c}_i,\ t + 1) = f_i^{*}(\mathbf{x},\ t)$$

### 3. Collision: particles relax

At each point, populations then collide and move toward a local equilibrium that has the same density and momentum:

$$f_i^{\mathrm{eq}} = w_i\,\rho\left[1 + 3\,\mathbf{c}_i\!\cdot\!\mathbf{u} + \tfrac{9}{2}(\mathbf{c}_i\!\cdot\!\mathbf{u})^2 - \tfrac{3}{2}|\mathbf{u}|^2\right]$$

$$f_i^{*} = f_i - \frac{1}{\tau}\left(f_i - f_i^{\mathrm{eq}}\right)$$

The relaxation time $\tau$ sets how quickly this happens. Collision conserves mass and momentum, which is why it produces real fluid behaviour.
"""

#%% code id=gif_stream hidecode
gif_html(@asset(bytes, "assets/stream_collide.gif"),
    "Looping schematic: arrows move from neighbouring nodes into one node, then even out in length",
    "A schematic of one time step around one node, with illustrative arrow lengths. Blue arrows run along the axes, orange along the diagonals.";
    maxwidth = 420)

#%% md id=physics_limit
@md raw"""
### 4. From particles back to fluid

A mathematical expansion, the Chapman–Enskog analysis, shows that at low speed these two simple steps reproduce the Navier–Stokes equations. It also ties the relaxation time to viscosity:

$$\nu = \tfrac{1}{3}\left(\tau - \tfrac{1}{2}\right)$$

The formula also marks a stability limit. As $\tau$ approaches $\tfrac12$, viscosity approaches zero and the simple scheme becomes unstable. Fast, thin-boundary-layer flows need exactly that regime, which is why high Reynolds numbers remain unfinished work here.

Combining this with $\mathrm{Re} = uN/\nu$, for a body $N$ nodes long and lattice speed $u$, gives $\tau - \tfrac12 = 3uN/\mathrm{Re}$. The chart below plots that formula, so it involves no simulation. Choose a grid size and see where the line crosses the solver's warning level at $\tau = 0.51$. At $u = 0.05$, reaching Re = 100,000 above that level would take about 6,700 nodes along the body.
"""

#%% code id=chart_tau hidecode
let reynolds = 10 .^ range(1, 5; length = 41), lattice_speed = 0.05
    @bind body_nodes Select([64, 128, 256, 512, 1024, 2048], 256; label = "Nodes along the body")
    margin(n) = 3 * lattice_speed * n ./ reynolds
    echart(:line, reynolds, @replay(body_nodes, margin(body_nodes));
        title = (text = "How close τ gets to ½ as Reynolds number grows, u = 0.05", textStyle = (fontSize = 14,)),
        symbol = :none, lineStyle = (color = COLOR_A, width = 2), itemStyle = (color = COLOR_A,),
        markLine = (symbol = :none, silent = true, label = (formatter = "τ = 0.51: solver warns", position = :insideEndTop),
                    lineStyle = (color = COLOR_GUIDE, type = :solid, width = 1), data = [(yAxis = 0.01,)]),
        grid = (left = 16, right = 28, top = 56, bottom = 44, containLabel = true),
        xAxis = (type = :log, name = "Reynolds number", nameLocation = :middle, nameGap = 30, min = 10, max = 100000),
        yAxis = (type = :log, name = "τ − ½", min = 0.0001, max = 100),
        tooltip = (trigger = :axis,), toolbox = chart_tools, height = 360)
end

#%% md id=trt_note
@md raw"""
This solver's default collision is **TRT** (two relaxation times). It relaxes even and odd parts of the populations separately. With the particular combination $\Lambda = 3/16$, a straight wall sits exactly where it should for any viscosity. Without it, in the simpler BGK scheme, the wall's effective position shifts with $\tau$.
"""

#%% md id=py_physics
### The same physics in the project's Python

Streaming and collision from the NumPy reference solver, `src/lbm/streaming.py` and `src/lbm/collision.py`. The array `non_eq` is $f_i - f_i^{\mathrm{eq}}$, and `omega_plus` and `omega_minus` are TRT's two relaxation rates:

```python
def pull_stream(lattice: VelocitySet, f_post, xp=np):
    """Return f_i(x) = f_post_i(x - c_i) with periodic wrap-around, as a new array."""
    axes = tuple(range(lattice.d))
    return xp.stack(
        [xp.roll(f_post[i], shift=index_shift(c_i), axis=axes) for i, c_i in enumerate(lattice.c)]
    )
```

```python
delta_rho, u = pre_collision_moments(lattice, f, force)
non_eq = f - equilibrium(lattice, delta_rho, u, xp)
non_eq_opp = non_eq[list(lattice.opposite)]
post = (
    f - (0.5 * omega_plus) * (non_eq + non_eq_opp) - (0.5 * omega_minus) * (non_eq - non_eq_opp)
)
if any(not _is_zero(f_a) for f_a in force):
    post = post + guo_source(lattice, u, force, omega_plus, omega_minus, xp)
return post
```

#%% md id=boundaries
@md"""
## Walls, curved bodies and open ends

Populations that hit a solid need a rule for what happens next. This solver implements several, and it compares them directly.

| Problem | Method | Idea |
|---|---|---|
| Straight wall | Halfway bounce-back | A population hitting a wall returns the way it came |
| Moving wall | Ladd correction | Bounce-back plus a term that adds the wall's momentum |
| Curved body | Bouzidi interpolated bounce-back | Uses how far along each grid link the true surface sits |
| Curved body | Immersed boundary method (IBM) | Surface points push on the fluid with local forces |
| Inlet and outlet | Zou–He | Solves for missing populations from a set velocity or pressure |
| Force on a body | Momentum exchange | Adds up momentum transferred across each wall link |
"""

#%% code id=gif_bounce hidecode
gif_html(@asset(bytes, "assets/bounce_back.gif"),
    "Looping schematic: an arrow travels from a fluid node to a wall and returns reversed",
    "A schematic of halfway bounce-back, the simplest of these rules: the wall sits halfway along the link between a fluid node and a solid one.";
    maxwidth = 420)

#%% md id=boundaries_note
@md"""
Plain bounce-back turns a circle into grid-shaped stairs. These three problems have known answers, so they show what the smarter methods gain, and lower is better. In the 2D array the staircase error wanders with no clean trend, IBM falls at first order, and Bouzidi falls at second order, reaching about 0.001 % at radius 24. The dashed lines show an ideal second-order trend for comparison.
"""

#%% code id=chart_curved_array hidecode
let R = [4.04, 6.06, 8.07, 12.1, 16.15, 24.2]
    loglog_chart("2D cylinder array, Stokes drag vs Sangani–Acrivos", "cylinder radius [nodes]", "|drag error| [%]", (4, 32),
        curve(R, [0.562, 2.654, 1.154, 1.244, 0.449, 0.315], "Staircase", COLOR_B; symbol = :diamond),
        curve(R[1:4], [12.588, 7.533, 5.357, 3.384], "IBM", COLOR_C; symbol = :triangle),
        curve(R, [0.723, 0.178, 0.101, 0.034, 0.038, 0.001], "Bouzidi", COLOR_A),
        guide(R, 0.034 * (12.1 / R[end])^2, 2, "Second-order guide"))
end

#%% code id=chart_pipe hidecode
let R = [4.3, 6.3, 8.3, 12.3, 16.3, 24.3]
    loglog_chart("3D pipe flow vs the exact Hagen–Poiseuille profile", "pipe radius [nodes]", "relative L₂ error", (4, 32),
        curve(R, [6.304e-2, 9.867e-2, 3.362e-2, 1.576e-2, 1.383e-2, 8.626e-3], "Staircase", COLOR_B; symbol = :diamond),
        curve(R, [9.658e-3, 1.025e-2, 2.497e-3, 7.107e-4, 5.875e-4, 1.873e-4], "Bouzidi", COLOR_A),
        guide(R, 1.873e-4, 2, "Second-order guide"))
end

#%% code id=chart_sphere_array hidecode
let R = [4.28, 6.42, 8.55]
    loglog_chart("3D sphere array, Stokes drag: only three grid sizes", "sphere radius [nodes]", "|drag error| [%]", (4, 16),
        curve(R, [3.740, 0.026, 0.955], "Staircase", COLOR_B; symbol = :diamond),
        curve(R, [2.626, 0.948, 0.443], "Bouzidi", COLOR_A),
        guide(R, 0.443, 2, "Second-order guide"))
end

#%% md id=gpu
@md raw"""
## Making the GPU fast

### Memory is the speed limit

LBM does little arithmetic per point but moves a lot of data. A 2D update in float32 reads nine numbers and writes nine: 72 bytes. A benchmark measured this card's memory at about 156 GB/s, which caps speed:

$$\frac{156\ \text{GB/s}}{72\ \text{bytes per update}} \approx 2{,}170\ \text{million updates per second}$$

So the engineering question is how close the code gets to that ceiling. Faster arithmetic can't help once memory is the bottleneck.

### A fused kernel

Written as ordinary GPU array code, one time step launches about 100 small GPU programs. A *fused kernel* combines streaming, walls and collision into one program that handles each point in a single pass. That change alone gave a 37× speedup.
"""

#%% code id=chart_backends hidecode
let table = read_table(@asset "assets/data/bench_2d.csv")
    at_2048 = [i for i in eachindex(table["size"]) if table["size"][i] == "2048"]
    speed(backend) = round(Int, only(numbers(table["mlups"])[i] for i in at_2048 if table["backend"][i] == backend))
    names = ["NumPy on CPU (1024²)", "CuPy arrays", "Tiled kernel", "AA in-place kernel", "Two-lattice kernel"]
    echart(:bar, names, [6, 57, speed("cuda-tiled"), speed("cuda-aa"), speed("cuda-naive")];
        title = (text = "2D speed, float32 (2048² unless noted)", textStyle = (fontSize = 14,)),
        itemStyle = (color = COLOR_A, borderRadius = [4, 4, 0, 0]), barMaxWidth = 56,
        grid = (left = 16, right = 28, top = 64, bottom = 16, containLabel = true),
        yAxis = (type = :log, name = "million updates/s", nameTextStyle = (align = :left,), min = 1),
        xAxis = (type = :category, data = names, axisLabel = (interval = 0, width = 90, overflow = :break)),
        label = (show = true, position = :top), toolbox = chart_tools, height = 380)
end

#%% md id=py_bench
@md"""
The speed numbers come from `benchmarks/bench_mlups.py`. It times a run, converts that to million lattice updates per second (MLUPS), then converts that to the memory bandwidth used. Each update reads and writes `q` values, hence the factor of 2:

```python
mlups = nodes * steps / seconds / 1e6
bandwidth = mlups * 1e6 * 2 * q * itemsize / 1e9
```

The three kernel bars come from the latest benchmark file. The NumPy and CuPy bars come from earlier runs, and kernel speeds differ by about 1 % between runs.
"""

#%% md id=kernel_code
@md"""
Here is the core of the two-lattice kernel. One thread runs this for each grid point:

```cpp
real_t f[Q];
#pragma unroll
for (int i = 0; i < Q; ++i) {
    const size_t src = neighbour<-1>(i, n, nx, ny, nz);
    if (solid[src] == SOLID) {
        // Halfway bounce-back: the population that left this node towards the wall.
        f[i] = f_src[opp(i) * n_nodes + n.index] + wall_term(i, wall_u, src, n_nodes);
    } else {
        f[i] = f_src[i * n_nodes + src];
    }
}

collide_node(f, r);

#pragma unroll
for (int i = 0; i < Q; ++i) f_dst[i * n_nodes + n.index] = f[i];
```

### Three designs, tested against each other

- **Two-lattice:** read from one copy of the grid and write to another. Simple and fastest, but it uses twice the memory.
- **AA pattern:** update a single grid in place, alternating two kinds of step. It uses half the memory and almost matches the two-lattice kernel, which matters on a 6 GB card.
- **Tiled:** copy neighbouring data through fast on-chip shared memory, a well-known optimisation from older GPUs. On this card it's *slower*, and the gap widens as the grid grows.
"""

#%% code id=chart_fraction hidecode
let table = read_table(@asset "assets/data/bench_2d.csv")
    sizes = ["1024", "2048", "4096"]
    labels = sizes .* "²"
    share(backend) = [100 * only(numbers(table["fraction_of_peak"])[i] for i in eachindex(table["size"])
                                 if table["backend"][i] == backend && table["size"][i] == s) for s in sizes]
    tag(name) = (show = true, formatter = name, color = "inherit", fontSize = 12)
    echart(curve(labels, share("cuda-naive"), "Two-lattice", COLOR_A; endLabel = tag("Two-lattice")),
           curve(labels, share("cuda-aa"), "AA in-place", COLOR_B; symbol = :diamond, endLabel = tag("AA")),
           curve(labels, share("cuda-tiled"), "Tiled", COLOR_C; symbol = :triangle, endLabel = tag("Tiled"));
        title = (text = "Share of measured memory bandwidth used, 2D float32", textStyle = (fontSize = 14,)),
        legend = (top = 26, left = 0),
        grid = (left = 16, right = 90, top = 88, bottom = 16, containLabel = true),
        xAxis = (type = :category, data = labels, boundaryGap = false),
        yAxis = (name = "% of peak", nameTextStyle = (align = :left,), min = 80, max = 100),
        tooltip = (trigger = :axis,), toolbox = chart_tools, height = 380)
end

#%% md id=gpu_more
@md"""
Three other choices matter:

- **Registers, not memory.** Per-thread arrays stay in registers, and every kernel uses 0 bytes of local memory.
- **One source for 2D and 3D.** A 2D grid compiles as a 3D grid with one layer, where the z terms are compile-time zeros. So 3D support didn't slow 2D down.
- **float32 for production.** This consumer GPU runs float64 at 1/64 of the float32 rate, which drops speed to about 280–310 million updates/s. Validation results match to four digits, so float32 is the default.
"""

#%% code id=chart_3d hidecode
let table = read_table(@asset "assets/data/bench_3d.csv")
    sizes = ["64", "96", "128", "192", "256"]
    labels = sizes .* "³"
    speed(backend) = [only(numbers(table["mlups"])[i] for i in eachindex(table["size"])
                           if table["backend"][i] == backend && table["size"][i] == s) for s in sizes]
    memory_limit = 156e9 / 152 / 1e6
    echart(curve(labels, speed("cuda-naive"), "Two-lattice", COLOR_A;
               markLine = (symbol = :none, silent = true,
                   label = (formatter = "memory limit ≈ $(round(Int, memory_limit))", position = :insideEndTop),
                   lineStyle = (color = COLOR_GUIDE, type = :solid, width = 1), data = [(yAxis = memory_limit,)])),
           curve(labels, speed("cuda-aa"), "AA in-place", COLOR_B; symbol = :diamond);
        title = (text = "3D speed, D3Q19 float32", textStyle = (fontSize = 14,)),
        legend = (top = 26, left = 0),
        grid = (left = 16, right = 28, top = 88, bottom = 16, containLabel = true),
        xAxis = (type = :category, data = labels, boundaryGap = false),
        yAxis = (name = "million updates/s", nameTextStyle = (align = :left,), min = 900, max = 1050),
        tooltip = (trigger = :axis,), toolbox = chart_tools, height = 380)
end

#%% md id=validation
@md"""
A 3D update moves 152 bytes, so the same memory limit is about 1,030 million updates per second.

## Is it correct?

Speed means nothing if the answers are wrong, so every case below is compared with an exact solution or a published reference.

| Test | What it checks | Result |
|---|---|---|
| Poiseuille channel flow | Walls and driving force | TRT matches the exact parabola to 3e-13 |
| Taylor–Green vortex | Viscosity, grid accuracy | Convergence order 2.00; decay-rate error 0.4 % at N = 32 |
| Lid-driven cavity, Re = 1000 | Moving walls, stability | Within 0.9 % of Ghia et al. (1982) |
| 3D ABC flow | 3D scheme vs exact solution | Order 2.0 from 16³ to 128³ |
| 3D square duct | Walls in two directions | Order 2.0 vs Fourier series |
| Stokes cylinder array | Curved walls | Bouzidi −0.10 % at R = 8 vs Sangani–Acrivos |
| Pipe flow (3D) | Curved wall in 3D | Bouzidi error 7–45× below staircase |
| Sphere, Re = 20 and 100 | 3D body in open flow | $C_D$ = 2.77 and 1.13 vs 2.74 and 1.09 (Clift et al.) |
| GPU vs NumPy | Implementation correctness | About 1e-17 in 2D and 5e-18 in 3D, float64 |

There were also over 300 automated tests when the 3D engine stage finished.
"""

#%% code id=fig_stage1 hidecode
figure_html(@asset(bytes, "assets/stage1_panels.png"),
    "Four panels: cavity flow, centreline velocity against Ghia data, Poiseuille error against relaxation time, and speed by backend",
    "2D core results. Top: Re = 1000 cavity flow and its match to Ghia's data. Bottom left: TRT stays at round-off level for every τ, while BGK's wall error follows the theory curve. Bottom right: speed of each version.")

#%% code id=gif_cavity hidecode
gif_html(@asset(bytes, "assets/cavity_spinup.gif"),
    "Looping animation of flow spinning up in a square cavity under a moving lid",
    "Spin-up of the Re = 1000 lid-driven cavity on a 256² grid, shown as vorticity. The moving lid drags a large central vortex into place.";
    maxwidth = 460)

#%% md id=py_plot
@md"""
Each validation case can plot its own comparison. This excerpt from `src/lbm/cases/poiseuille.py` draws the simulated channel profile against the exact one:

```python
fig, (ax_profile, ax_error) = plt.subplots(1, 2, figsize=(10, 4))
first = next(iter(results.values()))
ax_profile.plot(first.u_exact / first.u_exact.max(), first.y, "k-", label="exact")
for label, r in results.items():
    ax_profile.plot(r.u / r.u_exact.max(), r.y, "o", ms=4, label=label)
    ax_error.semilogy(r.y, np.abs(r.u - r.u_exact) / r.u_exact.max() + 1e-17, label=label)
```

The live charts on this page plot stored results: benchmark CSV files, the measured tables in `figures/make_figures.py` and its cached flow fields. Nothing was re-run to draw them. The animated schematics are drawings, and are labelled as such.
"""

#%% md id=cylinder_text
@md raw"""
### The cylinder benchmark

The Schäfer–Turek benchmark is a standard test with intervals agreed by several research groups. It places a cylinder in a channel. At Re = 20 the flow settles, and at Re = 100 it sheds vortices in a repeating pattern.

| Case | Quantity | This solver | Accepted interval |
|---|---|---|---|
| 2D-1, Re = 20, N = 40, $u_{\max}$ = 0.01875 | Drag $C_D$ | 5.589 | 5.57–5.59 |
| 2D-1, Re = 20, N = 40, $u_{\max}$ = 0.01875 | Lift $C_L$ | 0.01058 | 0.0104–0.0110 |
| 2D-2, Re = 100, N = 80, $u_{\max}$ = 0.025 | Peak drag | 3.238 | 3.22–3.24 |
| 2D-2, Re = 100, N = 80, $u_{\max}$ = 0.025 | Peak lift | 0.992 | 0.99–1.01 |
| 2D-2, Re = 100, N = 80, $u_{\max}$ = 0.025 | Strouhal number | 0.302 | 0.295–0.305 |
"""

#%% code id=gif_wake hidecode
gif_html(@asset(bytes, "assets/wake_cycle.gif"),
    "Looping animation of one vortex-shedding cycle close to the cylinder",
    "One full shedding cycle close to the cylinder, cut from a stored N = 80 run at u_max = 0.05 (St = 0.302). Red and blue mark opposite spin. This run's drag peak is 3.28, so the table's in-interval 3.238 is a different run at half that speed.")

#%% md id=forces_note
@md raw"""
The chart below shows a coarser stored run, at N = 40 and $u_{\max}$ = 0.05. Drag peaks near 3.28, above the shaded interval, while lift stays close to its accepted peak. Drag oscillates twice as fast as lift, because each shed vortex pushes the cylinder to one side in turn but adds to its drag every time. Most of the drag excess at this speed is the compressibility error explained further down: the stored N = 80 run at the same speed still peaks at 3.28, while the in-interval result used N = 80 at half the speed. Drag the slider under the chart to zoom into a few cycles.
"""

#%% code id=chart_forces hidecode
let table = read_table(@asset "assets/data/forces_n40.csv")
    t, cd, cl = numbers(table["t"]), numbers(table["cd"]), numbers(table["cl"])
    band(lo, hi) = (silent = true, itemStyle = (color = "rgba(25,158,112,0.18)",),
        label = (show = true, position = :insideTopRight, formatter = "accepted peak", color = "inherit"),
        data = [[(yAxis = lo,), (yAxis = hi,)]])
    trace(y, axis) = (type = :line, xAxisIndex = axis, yAxisIndex = axis, data = collect(zip(t, y)) .|> collect,
        symbol = :none, itemStyle = (color = COLOR_A,), lineStyle = (color = COLOR_A, width = 2))
    echart(;
        title = (text = "Drag and lift over the last 25 convective times, N = 40, u_max = 0.05", textStyle = (fontSize = 14,)),
        grid = [(left = 56, right = 28, top = 48, height = 150), (left = 56, right = 28, top = 240, height = 150)],
        xAxis = [(type = :value, gridIndex = 0, min = 0, max = 25, axisLabel = (show = false,)),
                 (type = :value, gridIndex = 1, min = 0, max = 25, name = "t U / D", nameLocation = :middle, nameGap = 26)],
        yAxis = [(type = :value, gridIndex = 0, name = "C_D", min = 3.15, max = 3.30),
                 (type = :value, gridIndex = 1, name = "C_L", min = -1.2, max = 1.2)],
        axisPointer = (link = [(xAxisIndex = :all,)],),
        dataZoom = [(type = :inside, xAxisIndex = [0, 1]), (type = :slider, xAxisIndex = [0, 1], bottom = 8, height = 22)],
        tooltip = (trigger = :axis,),
        series = [merge(trace(cd, 0), (name = "C_D", markArea = band(3.22, 3.24))),
                  merge(trace(cl, 1), (name = "C_L", markArea = band(0.99, 1.01)))],
        legend = false, toolbox = chart_tools, height = 480)
end

#%% md id=conv3d_note
@md"""
### 3D checks

Two 3D flows have exact solutions to compare against. In both, doubling the resolution cuts the error by four, which is what second-order theory predicts. The last figure in this section shows a sphere at Re = 100, as a slice through its centre.
"""

#%% code id=chart_abc hidecode
let N = [16, 24, 32, 48, 64, 96, 128]
    errors = [6.458e-3, 2.849e-3, 1.623e-3, 7.137e-4, 4.033e-4, 1.787e-4, 1.022e-4]
    loglog_chart("3D ABC flow vs its exact viscous decay", "grid size N (N³ nodes)", "relative L₂ velocity error", (16, 128),
        curve(N, errors, "This solver", COLOR_A), guide(N, errors[end], 2, "Second-order guide"))
end

#%% code id=chart_duct hidecode
let H = [8, 16, 32, 64]
    errors = [4.008e-3, 8.758e-4, 2.093e-4, 5.164e-5]
    loglog_chart("3D square duct vs its Fourier-series solution", "duct height [nodes]", "relative L₂ error", (8, 64),
        curve(H, errors, "This solver", COLOR_A), guide(H, errors[end], 2, "Second-order guide"))
end

#%% code id=fig_sphere hidecode
figure_html(@asset(bytes, "assets/sphere_re100_wake.png"),
    "Speed field around a sphere with a closed recirculation bubble behind it",
    "A sphere at Re = 100 in 3D, showing a slice through its centre. The orange line outlines the region where flow runs backward.")

#%% md id=sphere_note
@md"""
Move the slider to read the same stored field along lines parallel to the axis. Close to the axis the velocity starts negative, which is the backward flow in the bubble, and first turns positive about 1.44 diameters from the sphere's centre on this coarse N = 16 grid. Further from the axis, the flow outside the wake runs slightly faster than the free stream.
"""

#%% code id=chart_sphere_axis hidecode
let table = read_table(@asset "assets/data/sphere_wake.csv")
    x = numbers(table["x"])
    columns = [numbers(table[name]) for name in sort(filter(!=("x"), collect(keys(table))); by = name -> parse(Float64, name[2:end]))]
    @bind distance Slider(0.03125:0.25:1.03125; label = "Distance from the axis, in diameters")
    profile(d) = columns[round(Int, (d - 0.03125) / 0.25) + 1]
    echart(:line, x, @replay(distance, profile(distance));
        title = (text = "Streamwise velocity behind the sphere", textStyle = (fontSize = 14,)),
        symbol = :none, lineStyle = (color = COLOR_A, width = 2), itemStyle = (color = COLOR_A,),
        markLine = (symbol = :none, silent = true, label = (formatter = "u = 0", position = :insideEndTop),
                    lineStyle = (color = COLOR_GUIDE, type = :solid, width = 1), data = [(yAxis = 0,)]),
        grid = (left = 16, right = 28, top = 64, bottom = 44, containLabel = true),
        xAxis = (type = :value, name = "distance from sphere centre, in diameters", nameLocation = :middle, nameGap = 30, min = 0, max = 9, interval = 1),
        yAxis = (name = "uₓ / U", min = -0.2, max = 1.2, interval = 0.2),
        tooltip = (trigger = :axis,), toolbox = chart_tools, height = 360)
end

#%% md id=errors
@md"""
## Two errors that didn't announce themselves

The most useful results came from numbers that looked almost right.

**A drag error that better resolution didn't fix.** Cylinder drag came out about 2 % too high, and using a finer grid didn't help. That pointed away from grid error. Plotting drag against the square of the flow speed gave a straight line, so the cause was LBM's slight compressibility. The fix was running at a lower lattice velocity, and the line extrapolates to $C_D \approx 5.58$ at zero Mach number, inside the accepted interval.
"""

#%% code id=chart_ma hidecode
let u = [0.075, 0.0375, 0.01875]
    cd = [5.694, 5.609, 5.589]
    x = u .^ 2
    mean_x, mean_cd = sum(x) / 3, sum(cd) / 3
    slope = sum((x .- mean_x) .* (cd .- mean_cd)) / sum((x .- mean_x) .^ 2)
    intercept = mean_cd - slope * mean_x
    fit_x = [0.0, 0.006]
    echart(series(:line, fit_x, intercept .+ slope .* fit_x; name = "Straight-line fit", symbol = :none,
               itemStyle = (color = COLOR_GUIDE,), lineStyle = (color = COLOR_GUIDE, width = 1.5, type = :dashed),
               tooltip = (show = false,),
               markArea = (silent = true, itemStyle = (color = "rgba(25,158,112,0.18)",),
                   label = (show = true, position = :insideTopRight, formatter = "accepted 5.57–5.59", color = "inherit"),
                   data = [[(yAxis = 5.57,), (yAxis = 5.59,)]])),
           series(:scatter, x, cd; name = "Measured, N = 40", symbolSize = 11, itemStyle = (color = COLOR_A,));
        title = (text = "Cylinder drag against squared lattice speed", textStyle = (fontSize = 14,)),
        legend = (top = 26, left = 0),
        grid = (left = 16, right = 28, top = 88, bottom = 44, containLabel = true),
        xAxis = (type = :value, name = "u_max² in lattice units (proportional to Ma²)", nameLocation = :middle, nameGap = 30, min = 0, max = 0.006),
        yAxis = (name = "C_D", nameTextStyle = (align = :left,), min = 5.55, max = 5.72),
        tooltip = (trigger = :item,), toolbox = chart_tools, height = 360)
end

#%% md id=errors2
@md"""
**A blow-up 140,000 steps in.** A run looked healthy, then its mass grew exponentially. The cause was inconsistent treatment of Zou–He inlet and outlet nodes at the channel corners. Giving those nodes the full Zou–He treatment fixed it.
"""

#%% md id=new_intro
@md"""
## What's new: getting ready for moving bodies

The next stage of the project puts bodies in motion: falling, oscillating and flapping shapes whose movement is solved together with the flow. That needs a faster immersed boundary, open boundaries that don't ring, a collision model that survives thin viscosity, and proof that a 3D wake comes out right. This round built and measured each of those. Every number in this section comes from a stored run record that lists its parameters, GPU, library versions and code commit, and every test runs on each push to GitHub.
"""

#%% md id=storage16
@md raw"""
### Half the bytes: 16-bit storage

Memory is the speed limit, so storing each population in 16 bits instead of 32 halves the traffic. The kernels still compute in float32: they decode a value when they load it and encode it when they store it. This works because the solver stores $f_i - w_i$, the small deviation from the rest weight, which fits a narrow format well (after Lehmann et al. 2022). There are two formats. `float16s` is the standard half-precision type, scaled, and costs one hardware instruction. `float16c` is a custom layout with one more bit of precision, and its encode is integer work, so it's slower.

The chart compares both formats with float32 on the laptop RTX 3050 and on a cloud NVIDIA L4. Click a legend entry to hide a format.
"""

#%% code id=chart_storage hidecode
let table = read_table(@asset "assets/data/bench_summary.csv")
    groups = [("rtx3050-6gb-laptop", "2", "4096", "RTX 3050, 2D 4096²"), ("l4", "2", "4096", "L4, 2D 4096²"),
              ("rtx3050-6gb-laptop", "3", "256", "RTX 3050, 3D 256³"), ("l4", "3", "256", "L4, 3D 256³")]
    labels = [g[4] for g in groups]
    rows = eachindex(table["gpu"])
    speed(storage) = [round(Int, first(numbers(table["mlups"])[i] for i in rows
                          if table["gpu"][i] == gpu && table["dim"][i] == dim && table["size"][i] == size &&
                             table["variant"][i] == "cuda-naive" && table["dtype"][i] == "float32" &&
                             table["storage"][i] == storage)) for (gpu, dim, size, _) in groups]
    bars(storage, color) = series(:bar, labels, speed(storage); name = storage, barMaxWidth = 36,
        itemStyle = (color = color, borderRadius = [3, 3, 0, 0]), label = (show = true, position = :top, fontSize = 11))
    echart(bars("float32", COLOR_A), bars("float16s", COLOR_B), bars("float16c", COLOR_C);
        title = (text = "Two-lattice kernel speed by storage format and GPU", textStyle = (fontSize = 14,)),
        legend = (top = 26, left = 0),
        grid = (left = 16, right = 28, top = 88, bottom = 16, containLabel = true),
        xAxis = (type = :category, data = labels, axisLabel = (interval = 0, width = 90, overflow = :break)),
        yAxis = (name = "million updates/s", nameTextStyle = (align = :left,), min = 0),
        tooltip = (trigger = :axis,), toolbox = chart_tools, height = 400)
end

#%% md id=storage_cost
@md raw"""
`float16s` runs at about 1.9× float32. The L4 runs everything about 1.5× faster than the laptop card, the same ratio as their measured memory bandwidths (231 against 150 GB/s), which is what a memory-bound code should do.

The speed has a measured cost. In flow that is nearly steady, each step changes a population by less than half a 16-bit rounding step, so rounding hands back the old value and the run freezes short of the true answer. That error grows like $H^2/\nu$, where $H$ is the distance the flow must diffuse across. Unsteady flow keeps every population moving and shows no measurable cost. The rule the solver follows: 16-bit storage keeps steady-flow error under about 1 % only while $H^2/\nu \lesssim 700$, and for strongly unsteady flow `float16s` is the fastest option at no cost.
"""

#%% code id=fig_precision hidecode
figure_html(@asset(bytes, "assets/precision_accuracy.png"),
    "Error of float32, float16s and float16c storage on four validation cases",
    "Error of each storage format on four cases. The steady Poiseuille channel loses accuracy as H²/ν grows; the unsteady Taylor–Green vortex and the cavity show no measurable cost.")

#%% md id=regularized
@md raw"""
### Surviving thin viscosity: regularized collision

The τ → ½ limit from the physics section shows up as growing "ghost" moments, parts of the populations that carry no physical meaning. The new regularized collision keeps only the physical part of the non-equilibrium populations (density, momentum and stress) and resets the rest every step. On the 3D Taylor–Green vortex at Re = 1,600, a standard test of under-resolved turbulence, BGK and TRT blow up after 5–9 convective times. The regularized model runs to the end at both N = 32 and N = 64, and on stable cases its error matches BGK's.

It isn't free of limits. In the 2D lid-driven cavity below τ ≈ 0.54 it misbehaves at the corners where TRT converges, so TRT stays the default.
"""

#%% code id=fig_collision hidecode
figure_html(@asset(bytes, "assets/collision_comparison.png"),
    "Kinetic energy decay of the 3D Taylor–Green vortex for BGK, TRT and regularized collision",
    "3D Taylor–Green vortex at Re = 1,600: BGK and TRT diverge, the regularized model runs to 20 convective times.")

#%% md id=ibm_fused
@md raw"""
### A fast immersed boundary that can move

The immersed boundary used to be ordinary array code: a few dozen small GPU launches per step that kept only 35 % of empty-domain speed. It now runs as seven fused launches per step and keeps **88 %**, 2.5× the previous version on the same GPU, and still matches the NumPy reference to 1e-12 in float64.

Bodies can now follow any prescribed rigid motion. The standard test is a cylinder oscillating in still fluid (Dütsch et al. 1998, Re = 100, Keulegan–Carpenter number 5). Its in-line force is fitted with two coefficients, one for drag and one for added mass:

| Cylinder diameter | Drag coefficient | Added-mass coefficient |
|---|---|---|
| 20 nodes | 2.076 | 1.668 |
| 40 nodes | 2.064 | 1.551 |
| Dütsch et al. | 2.09 | 1.45 |

Drag is within 1.3 % at both sizes. Added mass is 7 % high at 40 nodes and converges at first order, because the immersed boundary's soft interface makes the cylinder act slightly larger. Extrapolating the two sizes gives 1.435, 1 % from the reference.
"""

#%% code id=fig_ibm hidecode
figure_html(@asset(bytes, "assets/ibm_throughput.png"),
    "Bar chart of throughput with the old and the fused immersed boundary against an empty domain",
    "2D cylinder on a 1024² grid: the fused immersed boundary keeps 88 % of empty-domain speed, up from 35 %.")

#%% code id=gif_oscillating hidecode
gif_html(@asset(bytes, "assets/oscillating_cylinder.gif"),
    "Looping animation of vorticity around a cylinder oscillating left and right",
    "Vorticity around the oscillating cylinder, 40 nodes across. Each stroke sheds a vortex pair that the cylinder meets on its way back.";
    maxwidth = 560)

#%% code id=fig_osc_force hidecode
figure_html(@asset(bytes, "assets/oscillating_cylinder_force.png"),
    "In-line force on the oscillating cylinder over several cycles compared with the fitted model",
    "In-line force over the last cycles, with the two-coefficient fit used for the table above.")

#%% md id=open_bc
@md raw"""
### Open boundaries that don't ring

A fixed-pressure outlet reflects sound waves back into the box, and without side walls to damp them they ring for hundreds of convective times. The new outlet lets an outgoing wave leave without creating a returning one: a pulse comes back with 0.914 of its amplitude from the old outlet and 0.0011 from the new one. On a sphere at Re = 100 the mean drag doesn't move, but its ripple falls from 3.5 % to 0.03 %. That is what makes the small force oscillations of a shedding wake measurable.

The first runs at Re = 200 and 300 still blew up, before a wake had even formed, and the blow-up started at the inlet. Computing the eigenvalues of the solver's exact one-step operator on a small box found a growing mode living on the first fluid column behind the inflow. It exists only in 3D, the same for five different inlet rules and for BGK and TRT, so no boundary rule could fix it. It limits the cell Reynolds number to about 6.25. What removes it is raising τ smoothly over the first four inlet columns. The ramp must be smooth, because an abrupt jump in τ creates a new mode at the jump. With it, the largest eigenvalue drops from 1.030 to 0.9987, and the Re = 100 drag changes by only 0.02 %.
"""

#%% code id=fig_re100_outlet hidecode
figure_html(@asset(bytes, "assets/sphere_re100_outlet.png"),
    "Sphere at Re = 100: drag history with the pressure and the non-reflecting outlet, and the wake",
    "Sphere at Re = 100, 16 nodes across: the non-reflecting outlet removes the acoustic ripple from the drag without moving its mean.")

#%% md id=re300
@md raw"""
### A 3D sphere wake at Re = 300

At Re = 300 the wake behind a sphere stops being steady and sheds hairpin vortices from one side, in a regular rhythm. Johnson & Patel (1999) is the standard reference: $C_D$ = 0.656, lift coefficient 0.069 and Strouhal number 0.137. The study ran the laptop GPU up to a sphere 32 nodes across, and a cloud L4 at 48 and 64 nodes. The largest grid has 512 × 512 × 1,026 nodes and took 4.8 hours.

From 24 nodes on, the wake sheds periodically, as it should. Lift agrees within 3 % and the Strouhal number is 3–6 % low. Drag was the weak point: 10.6 % high at 24 nodes. Each possible cause was tested separately. Lowering the Mach number, switching to float32 and lengthening or widening the box each changed drag by under 0.7 %. What was left was grid resolution at the wall: the boundary layer is only about $D/\sqrt{\mathrm{Re}}$ thick, 1.4 nodes at D = 24 and 3.7 at D = 64, and drag depends on wall shear.

The chart fits $C_D(D) = C_\infty + a\,D^{-p}$ to the four shedding grids. The fit settles at **0.670**, 2.1 % above Johnson & Patel and inside the 0.655–0.683 range of published simulations. The four grids aren't cleanly in the asymptotic range, so refitting on subsets that keep the finest grid gives a band of 0.667–0.682 rather than one sure number.
"""

#%% code id=chart_re300 hidecode
let fits = read_table(@asset "assets/data/re300_convergence.csv")
    row = only(i for i in eachindex(fits["fit"]) if fits["quantity"][i] == "cd" && fits["fit"][i] == "all grids")
    c_inf, a, p = (parse(Float64, fits[name][row]) for name in ("c_inf", "a", "p"))
    D = [24, 32, 48, 64]
    measured = [0.7248, 0.7065, 0.6851, 0.6828]
    fit_D = collect(range(20, 128; length = 60))
    echart(series(:line, fit_D, [round(c_inf + a * d^-p; digits = 4) for d in fit_D]; name = "Power-law fit",
               symbol = :none, itemStyle = (color = COLOR_GUIDE,), lineStyle = (color = COLOR_GUIDE, width = 1.5, type = :dashed),
               tooltip = (show = false,),
               markArea = (silent = true, itemStyle = (color = "rgba(25,158,112,0.18)",),
                   label = (show = true, position = :insideTopRight, formatter = "published simulations 0.655–0.683", color = "inherit"),
                   data = [[(yAxis = 0.655,), (yAxis = 0.683,)]]),
               markLine = (symbol = :none, silent = true,
                   label = (formatter = "fit limit $(rpad(round(c_inf; digits = 3), 5, "0"))", position = :insideEndBottom),
                   lineStyle = (color = COLOR_GUIDE, type = :solid, width = 1), data = [(yAxis = c_inf,)])),
           series(:scatter, D, measured; name = "Measured, float16s", symbolSize = 11, itemStyle = (color = COLOR_A,)),
           series(:scatter, [128], [0.656]; name = "Johnson & Patel 1999", symbol = :diamond, symbolSize = 13,
               itemStyle = (color = COLOR_B,));
        title = (text = "Sphere drag at Re = 300 as the grid gets finer", textStyle = (fontSize = 14,)),
        legend = (top = 26, left = 0),
        grid = (left = 16, right = 28, top = 88, bottom = 44, containLabel = true),
        xAxis = (type = :value, name = "sphere diameter [nodes]", nameLocation = :middle, nameGap = 30, min = 20, max = 140, interval = 20),
        yAxis = (name = "C_D", nameTextStyle = (align = :left,), min = 0.64, max = 0.74),
        tooltip = (trigger = :item,), toolbox = chart_tools, height = 380)
end

#%% md id=re300_figs_note
@md"""
The Johnson & Patel point is drawn at the chart's right edge only so it can be compared with the fit's limit; it isn't tied to a grid size. Below are the stored force histories from the resolution study, then the wake itself in 3D.
"""

#%% code id=fig_re300 hidecode
figure_html(@asset(bytes, "assets/sphere_re300_study.png"),
    "Vorticity snapshots of the shedding wake behind a sphere 24 nodes across, with its drag and lift histories, lift spectrum and the drag and Strouhal number at each grid size",
    "Re = 300 with the sphere 24 nodes across (float32, RTX 3050): four snapshots of the shedding wake, the drag and lift histories, the lift spectrum, and how drag and Strouhal number move with grid size.")

#%% code id=fig_wake3d hidecode
figure_html(@asset(bytes, "assets/wake3d_d48.png"),
    "3D view of vortex cores behind a sphere, coloured by streamwise vorticity",
    "The Re = 300 wake with the sphere 48 nodes across, run on the L4. Surfaces show vortex cores (Q-criterion), coloured by streamwise vorticity, with the hairpin vortices of a planar-symmetric wake.")

#%% code id=video_wake3d hidecode
HTML("""
<figure style="margin:1rem auto;max-width:720px">
  <video autoplay loop muted playsinline controls style="width:100%;height:auto;border-radius:6px;display:block"
         aria-label="Film of hairpin vortices shedding from a sphere, with the camera orbiting">
    <source src="data:video/mp4;base64,$(base64encode(@asset bytes "assets/wake3d_d48.mp4"))" type="video/mp4">
  </video>
  <figcaption style="font-size:.9em;opacity:.8;margin-top:.5rem">About two shedding periods of the same wake, from 301 stored 3D snapshots taken every 0.05 D/U, with the camera orbiting 40°.</figcaption>
</figure>""")

#%% md id=limits
@md"""
## What this project doesn't do yet

- **High Reynolds numbers.** The long-term goal of drag predictions up to Re = 100,000 hasn't been reached. The regularized model is the base for the turbulence models still to be built, and 3D tests so far stop at Re = 300.
- **Two-way coupled motion.** Bodies can follow a prescribed motion, but their motion isn't yet solved from the forces the fluid puts on them. That is the next stage.
- **Wind-tunnel validation.** Comparisons so far are against exact solutions, numerical benchmarks and published simulations, and no wind-tunnel sweep has been done.
- **Added mass on coarse grids.** The immersed boundary overestimates added mass by 7 % at 40 nodes across; moving-body runs should use at least that or extrapolate.
- **16-bit storage in steady flow.** It freezes short of the steady state once H²/ν passes about 700, so steady cases should check against float32.
- **3D open flow speed.** A body with an inlet and outlet keeps 96 % of empty-domain speed in 2D, but 77–83 % in 3D.
- **Real-time visualisation** is still on the roadmap.

## Run it yourself

[Open the runnable notebook in Google Colab](https://colab.research.google.com/github/ShauryaAttreya37/High-Performance-LBM-On-GPU-/blob/main/notebooks/lbm_explainer.ipynb). It installs the package and runs small cases on the CPU reference solver, so it needs no GPU.

With an NVIDIA GPU and [uv](https://docs.astral.sh/uv/), the full kernels run locally:

```bash
git clone https://github.com/ShauryaAttreya37/High-Performance-LBM-On-GPU-.git
cd High-Performance-LBM-On-GPU-
uv sync --extra gpu
uv run python -m lbm.cases.lid_driven_cavity --re 1000 --n 256 --backend cuda-aa --dtype float32 --plot
uv run python benchmarks/bench_mlups.py --plot
```

## References

- T. Krüger et al., *The Lattice Boltzmann Method: Principles and Practice*, Springer (2017).
- I. Ginzburg, F. Verhaeghe, D. d'Humières, Two-relaxation-time lattice Boltzmann scheme, *Commun. Comput. Phys.* 3 (2008) 427.
- Z. Guo, C. Zheng, B. Shi, Discrete lattice effects on the forcing term, *Phys. Rev. E* 65 (2002) 046308.
- A. J. C. Ladd, Numerical simulations of particulate suspensions, *J. Fluid Mech.* 271 (1994) 285.
- U. Ghia, K. N. Ghia, C. T. Shin, High-Re solutions for incompressible flow, *J. Comput. Phys.* 48 (1982) 387.
- M. Bouzidi, M. Firdaouss, P. Lallemand, Momentum transfer of a Boltzmann-lattice fluid with boundaries, *Phys. Fluids* 13 (2001) 3452.
- Q. Zou, X. He, On pressure and velocity boundary conditions, *Phys. Fluids* 9 (1997) 1591.
- M. Schäfer, S. Turek, Benchmark computations of laminar flow around a cylinder, *Notes Numer. Fluid Mech.* 52 (1996) 547.
- A. S. Sangani, A. Acrivos, Slow flow past periodic arrays of cylinders, *Int. J. Multiphase Flow* 8 (1982) 193.
- M. Lehmann, M. J. Krause, G. Amati, M. Sega, J. Harting, S. Gekle, Accuracy and performance of the lattice Boltzmann method with 64-bit, 32-bit, and customized 16-bit number formats, *Phys. Rev. E* 106 (2022) 015308.
- H. Dütsch, F. Durst, S. Becker, H. Lienhart, Low-Reynolds-number flow around an oscillating circular cylinder, *J. Fluid Mech.* 360 (1998) 249.
- M. Uhlmann, An immersed boundary method with direct forcing for particulate flows, *J. Comput. Phys.* 209 (2005) 448.
- T. A. Johnson, V. C. Patel, Flow past a sphere up to a Reynolds number of 300, *J. Fluid Mech.* 378 (1999) 19.
- S. Liska, T. Colonius, A fast immersed boundary method for external incompressible viscous flows, *J. Comput. Phys.* 331 (2017) 257.
- The [README](https://github.com/ShauryaAttreya37/High-Performance-LBM-On-GPU-#references) has the full list.
"""

# ╔═╡ Slate.config · per-notebook settings (Settings panel)
#   docid = b2bf5569-a6a9-4815-87ed-366283bbc135
# ╚═╡
