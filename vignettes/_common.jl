# Shared presentation helpers for EcologicalCausalInference.jl vignettes.

using Markdown: Markdown
using Plots: Plots

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
Plots.default(;
    size = (740, 390), dpi = 200, legend = :topright, framestyle = :box,
    titlefontsize = 10, guidefontsize = 9, tickfontsize = 8, legendfontsize = 8,
    left_margin = 6Plots.mm, bottom_margin = 5Plots.mm, linewidth = 2,
)

fmt(x::Bool; digits = 3) = x ? "yes" : "no"
fmt(x::Integer; digits = 3) = string(x)
function fmt(x::AbstractFloat; digits = 3)
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    r = round(x; digits)
    return r == round(r) && digits <= 2 ? string(Int(round(r))) : string(r)
end
fmt(x::Rational; digits = 3) = "$(numerator(x))//$(denominator(x)) ($(round(Float64(x); digits)))"
fmt(x::Symbol; digits = 3) = "`:" * String(x) * "`"
fmt(::Nothing; digits = 3) = "—"
fmt(x; digits = 3) = string(x)

function md_table(header, rows; digits = 3)
    cell(x) = replace(x isa AbstractString ? x : fmt(x; digits), r"(?<!\\)\|" => "\\|")
    io = IOBuffer()
    println(io, "| ", join(cell.(header), " | "), " |")
    println(io, "|:--", repeat("|--:", length(header) - 1), "|")
    for r in rows
        println(io, "| ", join(cell.(r), " | "), " |")
    end
    return Markdown.parse(String(take!(io)))
end

struct PNGFigure{P}
    plot::P
end
png_figure(plot) = PNGFigure(plot)
Base.show(io::IO, m::MIME"image/png", f::PNGFigure) = show(io, m, f.plot)
Base.show(io::IO, ::MIME"text/plain", ::PNGFigure) = print(io, "figure")
