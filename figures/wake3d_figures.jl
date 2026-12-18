# 3D renders of the sphere wake: an iso-surface of the Q-criterion coloured by the
# streamwise vorticity, the sphere at its true radius, and a faint mid-plane slice of
# |u|/U. Rendered with GLMakie (offscreen window on the desktop's GPU; CairoMakie is
# the fallback). Included on demand by figures/make_figures.py (family wake3d); the
# snapshot dictionaries come from figures/data_wake.py: wake3d_snapshot.

using GLMakie, Meshing
using GLMakie.GeometryBasics: GLTriangleFace, Tessellation, normal_mesh

"Use GLMakie offscreen; fall back to CairoMakie when no window can be opened."
function wake3d_backend!()
    try
        GLMakie.activate!(visible = false)
        save(tempname() * ".png", Figure(size = (10, 10)))  # opens (and closes) a GL context
        return "GLMakie"
    catch err
        @warn "GLMakie unavailable, using CairoMakie" err
        CairoMakie.activate!()
        return "CairoMakie"
    end
end

"Integer ticks strictly inside the range of `v` (the end values collide at the corners)."
integer_ticks(v; step = 1) = collect(step * ceil(Int, (first(v) + 0.25) / step):step:floor(Int, last(v) - 0.25))

grid_range(v) = range(Float32(first(v)), Float32(last(v)); length = length(v))

"Q iso-surface (marching cubes): vertices and triangle faces in D units."
function iso_mesh(d, level)
    xs, ys, zs = grid_range(d["x"]), grid_range(d["y"]), grid_range(d["z"])
    verts, faces = isosurface(Array{Float32}(d["q"]), MarchingCubes(iso = Float32(level)), xs, ys, zs)
    return weld(verts, faces)
end

"""
Merge coincident vertices (marching cubes emits each one once per cube), so that the
vertex normals average over neighbouring faces and the surface shades smoothly.
"""
function weld(verts, faces)
    index, points = Dict{NTuple{3, Int32}, Int}(), Point3f[]
    key(v) = ntuple(i -> round(Int32, v[i] * 1f4), 3)
    map_ = map(verts) do v
        get!(index, key(v)) do
            push!(points, Point3f(v...))
            length(points)
        end
    end
    return points, [GLTriangleFace(map_[f[1]], map_[f[2]], map_[f[3]]) for f in faces]
end

"Trilinear interpolation of a (x, y, z) field `f` on the grid of `d` at point `p`."
function trilinear(d, f, p)
    x, y, z = d["x"], d["y"], d["z"]
    h = (x[end] - x[1]) / (length(x) - 1)
    ijk = ((p[1] - x[1]) / h, (p[2] - y[1]) / h, (p[3] - z[1]) / h)
    n = size(f)
    i = ntuple(a -> clamp(floor(Int, ijk[a]) + 1, 1, n[a] - 1), 3)
    t = ntuple(a -> clamp(ijk[a] - (i[a] - 1), 0.0, 1.0), 3)
    acc = 0.0
    for a in 0:1, b in 0:1, c in 0:1
        w = (a == 1 ? t[1] : 1 - t[1]) * (b == 1 ? t[2] : 1 - t[2]) * (c == 1 ? t[3] : 1 - t[3])
        acc += w * f[i[1] + a, i[2] + b, i[3] + c]
    end
    return acc
end

"Symmetric colour limit for omega_x: the 98th percentile of |omega_x| on the surface."
function omega_limit(values)
    a = sort(abs.(values))
    isempty(a) && return 1.0
    return nice_ceil(a[clamp(round(Int, 0.98 * length(a)), 1, length(a))])
end
nice_ceil(v) = (s = exp10(floor(log10(v))); ceil(v / s * 2) / 2 * s)

"""
Diverging map for surfaces: the same blue and red poles as DIVERGING, but a light
neutral midpoint, so near-zero omega_x reads as a lit grey surface rather than a hole
in the dark background.
"""
const DIVERGING_SURFACE = cgrad([colorant"#1c5cab", colorant"#3987e5", colorant"#b9b8b0",
                                 colorant"#e66767", colorant"#b83a3a"])
const SPHERE_COLOUR = colorant"#9a9890"

"""
Axis3 in the project's dark style, D units, true aspect ratio, no box or grid: only the
three axis lines with ticks and labels. In a side view (no elevation) the y axis points
at the viewer, so its decorations are hidden.
"""
function wake3d_axis(pos, d; azimuth, elevation, hide_y = false, hide_z = false, viewmode = :fitzoom)
    side = hide_y || abs(elevation) < 0.1
    clear = (xgridvisible = false, ygridvisible = false, zgridvisible = false,
             xspinecolor_2 = :transparent, yspinecolor_2 = :transparent, zspinecolor_2 = :transparent,
             xspinecolor_3 = :transparent, yspinecolor_3 = :transparent, zspinecolor_3 = :transparent)
    Axis3(pos; aspect = :data, azimuth, elevation, viewmode, clear...,
          xlabel = L"x / D", ylabel = L"y / D", zlabel = L"z / D",
          limits = (extrema(d["x"]), extrema(d["y"]), extrema(d["z"])),
          xticks = integer_ticks(d["x"]; step = 2), yticks = integer_ticks(d["y"]),
          zticks = integer_ticks(d["z"]),
          xticklabelcolor = INK2, yticklabelcolor = INK2, zticklabelcolor = INK2,
          xspinecolor_1 = INK2, yspinecolor_1 = side ? :transparent : INK2,
          xlabeloffset = 40, ylabeloffset = 40, zlabeloffset = 50,
          ylabelvisible = !side, yticklabelsvisible = !side, yticksvisible = !side,
          zlabelvisible = !hide_z, zticklabelsvisible = !hide_z, zticksvisible = !hide_z,
          zspinecolor_1 = hide_z ? :transparent : INK2)
end

"The vortex iso-surface coloured by omega_x, as one mesh plot (replaced per snapshot)."
function vortex_surface!(ax, d, level, lim)
    pts, faces = iso_mesh(d, level)
    isempty(faces) && return nothing
    color = Float32[trilinear(d, d["omega_x"], p) for p in pts]
    # Welded vertices give averaged normals (smooth shading); lit from both sides because
    # marching-cubes normals may face inwards; a little specular shows the tube shape.
    return mesh!(ax, normal_mesh(pts, faces); color, colormap = DIVERGING_SURFACE,
                 colorrange = (-lim, lim), backlight = 1.0f0, diffuse = Vec3f(0.9),
                 specular = Vec3f(0.35), shininess = 24f0)
end

sphere!(ax, d) = mesh!(ax, normal_mesh(Tessellation(Sphere(Point3f(d["centre"]...), Float32(d["radius"])), 128));
                       color = SPHERE_COLOUR, diffuse = Vec3f(0.9), specular = Vec3f(0.3), shininess = 32f0)

"Key light from upstream, above and to the side, plus a soft ambient fill."
function key_light!(ax)
    set_ambient_light!(ax, RGBf(0.35, 0.35, 0.35))
    set_directional_light!(ax; direction = Vec3f(1, 0.6, -0.8), color = RGBf(0.9, 0.9, 0.9),
                           camera_relative = false)
end

"Title: Re, D, storage, GPU, time; subtitle: the iso level, its rule, and the display steps."
function wake3d_titles(d, level)
    re = round(Int, get(d, "reynolds", NaN))
    who = String[]
    haskey(d, "diameter") && push!(who, "D = $(round(Int, d["diameter"])) nodes")
    push!(who, String(get(d, "storage", "float32")))
    isempty(String(get(d, "gpu", ""))) || push!(who, gpu_short(d["gpu"]))
    title = "Sphere wake, Re = $re ($(join(who, ", "))): one snapshot of the periodic wake, t U/D = $(sig(d["time"], 4))"
    stride = haskey(d, "stride") ? "saved every $(round(Int, d["stride"])) nodes, " : ""
    sub = "Vortex cores: iso-surface Q = $(sig(level, 2)) (U/D)² ($(ISO_RULE_TEXT)), coloured by the streamwise vorticity. " *
          "Display only: Q masked within 1.5 cells of the wall and Q, ω_x smoothed with a Gaussian of σ = $(sig(d["smooth_d"], 2)) D ($(stride)cell = $(sig(d["spacing"], 2)) D)."
    return title, sub
end
const ISO_RULE_TEXT = "a quarter of the 99th percentile of the masked, smoothed Q downstream of x = 2 D, rounded to 1-2-5"

"One still: the iso-surface scene from one view, with its colour bar."
function wake3d_still(stem, d, level, lim; azimuth, elevation, label, hide_y = false, hide_z = false)
    backend = wake3d_backend!()
    with_theme(lbm_theme()) do
        fig = Figure(size = (1800, 950))
        title, sub = wake3d_titles(d, level)
        titles!(fig, title, sub * " View: $label.")
        ax = wake3d_axis(fig[3, 1], d; azimuth, elevation, hide_y, hide_z)
        key_light!(ax)
        sphere!(ax, d)
        vortex_surface!(ax, d, level, lim)
        Colorbar(fig[3, 2]; limits = (-lim, lim), colormap = DIVERGING_SURFACE,
                 label = L"\omega_x D / U", height = Relative(0.6))
        colgap!(fig.layout, 1, 70)  # room for the z ticks and label of the side view
        save(stem * ".png", fig; px_per_unit = 2)
    end
    CairoMakie.activate!()
    return backend
end

"""
Animation state: the figure, its axis, the replaceable iso-surface, the on-screen time
label and the video stream. Frames are added per snapshot by `wake3d_movie_add!`; the
camera holds still for `hold` frames at each end and orbits (eased) in between.
"""
mutable struct Wake3DMovie
    fig::Figure
    ax::Axis3
    surface::Any
    clock::Observable{String}
    stream::VideoStream
    level::Float64
    lim::Float64
    frame::Int
    total::Int
    hold::Int
    azimuths::Tuple{Float64, Float64}
end

function wake3d_movie_begin(d, level, lim, total; framerate = 30, azimuth = 1.20π,
                            elevation = 0.12π, orbit = deg2rad(50), dt = NaN, hold = 0,
                            size = (1440, 760), textscale = 1.0)
    azimuths = (azimuth, azimuth + orbit)
    wake3d_backend!()
    fig, ax, clock = with_theme(lbm_theme()) do
        fig = Figure(; size, fontsize = round(Int, 15 * textscale))
        title, _ = wake3d_titles(d, level)
        title = replace(title, r": one snapshot of the periodic wake.*" => ": vortex cores shedding from the sphere")
        sub = "Iso-surface Q = $(sig(level, 2)) (U/D)², coloured by the streamwise vorticity. Display only: Q masked at the wall, Q and ω_x smoothed with a Gaussian of σ = $(sig(d["smooth_d"], 2)) D.\n" *
              "Each saved snapshot ($(sig(dt, 2)) D/U apart) is shown in time order; only the camera is interpolated between them."
        Label(fig[1, :], title; fontsize = round(Int, 18 * textscale), font = :bold, halign = :left,
              tellwidth = false)
        Label(fig[2, :], sub; fontsize = round(Int, 13 * textscale), color = INK2, halign = :left,
              justification = :left, tellwidth = false)
        # :fitzoom fills the panel; the protrusions reserve room for the tick labels,
        # which otherwise slide off the figure edge as the camera orbits.
        ax = wake3d_axis(fig[3, 1], d; azimuth = azimuths[1], elevation, viewmode = :fitzoom)
        ax.protrusions = (110, 60, 70, 20)
        key_light!(ax)
        sphere!(ax, d)
        clock = Observable("")
        Label(fig[3, 1], clock; halign = :left, valign = :top, tellwidth = false, tellheight = false,
              fontsize = round(Int, 22 * textscale), color = INK, padding = (20, 0, 0, 10))
        Colorbar(fig[3, 2]; limits = (-lim, lim), colormap = DIVERGING_SURFACE,
                 label = L"\omega_x D / U", height = Relative(0.6))
        colgap!(fig.layout, 1, 90)  # keeps the y / z ticks of late views off the colour bar
        return fig, ax, clock
    end
    stream = VideoStream(fig; framerate, visible = false)
    return Wake3DMovie(fig, ax, nothing, clock, stream, level, lim, 0, total, hold, azimuths)
end

"Show snapshot `d` for `nframes` frames; the camera follows the eased orbit."
function wake3d_movie_add!(m::Wake3DMovie, d, nframes)
    m.surface === nothing || delete!(m.ax, m.surface)
    with_theme(lbm_theme()) do
        m.surface = vortex_surface!(m.ax, d, m.level, m.lim)
    end
    m.clock[] = "t U/D = $(rpad(string(round(d["time"]; digits = 2)), 6, '0'))"
    span = max(m.total - 2 * m.hold - 1, 1)
    for _ in 1:nframes
        s = clamp((m.frame - m.hold) / span, 0.0, 1.0)
        eased = s * s * (3 - 2 * s)  # smoothstep: the orbit starts and stops gently
        m.ax.azimuth[] = m.azimuths[1] + eased * (m.azimuths[2] - m.azimuths[1])
        recordframe!(m.stream)
        m.frame += 1
    end
    return m.frame
end

function wake3d_movie_end!(m::Wake3DMovie, path)
    save(path, m.stream)
    CairoMakie.activate!()
    return path
end
