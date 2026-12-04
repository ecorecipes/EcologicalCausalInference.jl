# Render the vignettes to Markdown, HTML and PDF, running the code ONCE.
#
#   julia +1.13 scripts/render_vignettes.jl                 # every vignette
#   julia +1.13 scripts/render_vignettes.jl 01 02           # only matching prefixes
#   julia +1.13 scripts/render_vignettes.jl --no-execute    # rebuild HTML/PDF from Markdown

const ROOT = normpath(joinpath(@__DIR__, ".."))
const VIG = joinpath(ROOT, "vignettes")
const SUPPORT = joinpath(VIG, "_pandoc")
const NO_EXECUTE = "--no-execute" in ARGS
const NO_INSTANTIATE = "--no-instantiate" in ARGS
const WANTED = filter(a -> !startswith(a, "--"), ARGS)

function vignette_dirs()
    return sort(
        filter(readdir(VIG)) do d
            return occursin(r"^\d+_", d) && isfile(joinpath(VIG, d, d * ".qmd")) &&
                (isempty(WANTED) || any(w -> startswith(d, w), WANTED))
        end
    )
end

function find_tex_path()
    Sys.which("lualatex") === nothing || return (true, ENV["PATH"])
    for base in (
            joinpath(homedir(), "Library", "TinyTeX", "bin"),
            joinpath(homedir(), ".TinyTeX", "bin"),
            joinpath(get(ENV, "APPDATA", homedir()), "TinyTeX", "bin"),
        )
        isdir(base) || continue
        for d in readdir(base; join = true)
            isdir(d) || continue
            any(startswith("lualatex"), readdir(d)) &&
                return (true, string(d, Sys.iswindows() ? ';' : ':', ENV["PATH"]))
        end
    end
    return (false, ENV["PATH"])
end

function font_installed(name::AbstractString)
    Sys.which("fc-list") === nothing && return false
    return !isempty(readchomp(`fc-list $name`))
end

function pdf_fonts()
    text = font_installed("STIX Two Text") && font_installed("STIX Two Math")
    vars = text ?
        [
            "-V", "mainfont=STIX Two Text", "-V", "sansfont=STIX Two Text", "-V",
            "mathfont=STIX Two Math", "-V", "mainfontfallback=STIX Two Math:", "-V",
            "sansfontfallback=STIX Two Math:",
        ] : String[]
    used = text ? "STIX Two Text and STIX Two Math" : "the LaTeX default text fonts"
    juliamono = normpath(joinpath(ROOT, "..", "fonts", "JuliaMono"))
    if isfile(joinpath(juliamono, "JuliaMono-Regular.ttf"))
        append!(
            vars,
            [
                "-V", "monofont=JuliaMono-Regular", "-V",
                "monofontoptions=Path=$(juliamono)/", "-V",
                "monofontoptions=Extension=.ttf", "-V",
                "monofontoptions=BoldFont=JuliaMono-Bold", "-V",
                "monofontoptions=ItalicFont=JuliaMono-RegularItalic", "-V",
                "monofontoptions=BoldItalicFont=JuliaMono-BoldItalic", "-V",
                "monofontoptions=Scale=MatchLowercase",
            ]
        )
        return vars, used * "; JuliaMono from " * juliamono
    end
    for mono in ("Menlo", "DejaVu Sans Mono")
        font_installed(mono) || continue
        append!(
            vars,
            ["-V", "monofont=$mono", "-V", "monofontoptions=Scale=MatchLowercase"]
        )
        return vars, used * "; $mono for code"
    end
    return vars, used * "; the LaTeX default monospace font"
end

function split_markdown(text::AbstractString)
    lines = split(text, '\n')
    m = match(r"^#\s+(.*)$", lines[1])
    m === nothing && error("the Markdown does not start with a title heading")
    title = String(strip(m.captures[1]))
    i = 2
    author = ""
    if i <= length(lines) && !isempty(strip(lines[i]))
        author = String(strip(lines[i]))
        i += 1
    end
    while i <= length(lines) && isempty(strip(lines[i]))
        i += 1
    end
    if i <= length(lines) && startswith(lines[i], "- [")
        while i <= length(lines) && !isempty(strip(lines[i]))
            i += 1
        end
    end
    return title, author, join(lines[i:end], '\n')
end

function retarget_links(body::AbstractString, ext::AbstractString)
    return replace(
        body,
        r"\]\(\.\./(\d+_[A-Za-z0-9_]+)/\1\.(?:md|qmd)\)" =>
            SubstitutionString("](../\\1/\\1.$ext)")
    )
end

function markdown_images(text::AbstractString)
    return replace(text, r"<img\s+src=\"([^\"]+)\"[^>]*/>"s => s"![](\1)")
end

function pandoc(dir, body, args)
    cmd = Cmd(`quarto pandoc --from gfm+tex_math_dollars $args`; dir)
    open(pipeline(cmd; stdout = stdout, stderr = stderr), "w") do io
        return write(io, body)
    end
    return nothing
end

function render(d::AbstractString, fontvars, has_latex::Bool)
    dir = joinpath(VIG, d)
    times = Dict{String, Float64}()
    if !NO_EXECUTE
        times["md"] = @elapsed run(Cmd(`quarto render $(d * ".qmd") --to gfm --quiet`; dir))
        if occursin("Precompiling packages", read(joinpath(dir, d * ".md"), String))
            @info "$d: precompilation output was captured; rendering once more"
            times["md"] += @elapsed run(
                Cmd(`quarto render $(d * ".qmd") --to gfm --quiet`; dir)
            )
        end
        md = joinpath(dir, d * ".md")
        write(md, markdown_images(read(md, String)))
    end
    title, author, body = split_markdown(read(joinpath(dir, d * ".md"), String))
    meta = [
        "--metadata", "title=$title", "--metadata", "author=$author", "--standalone",
        "--toc", "--toc-depth=3", "--shift-heading-level-by=-1",
    ]
    times["html"] = @elapsed pandoc(
        dir, retarget_links(body, "html"),
        [
            meta..., "--metadata", "lang=en-GB", "--to", "html5",
            "--embed-resources", "--mathml", "--css",
            joinpath(SUPPORT, "vignette.css"), "--output",
            d * ".html",
        ]
    )
    if has_latex
        times["pdf"] = @elapsed pandoc(
            dir, retarget_links(body, "pdf"),
            [
                meta..., "--pdf-engine=lualatex",
                "--number-sections", "-V", "documentclass=scrartcl",
                "-V", "papersize=a4", "-V", "colorlinks=true", "-V",
                "linkcolor=blue", "-V", "urlcolor=blue",
                fontvars..., "--include-in-header",
                joinpath(SUPPORT, "header.tex"), "--output",
                d * ".pdf",
            ]
        )
    end
    return times
end

function main()
    has_latex, new_path = find_tex_path()
    ENV["PATH"] = new_path
    haskey(ENV, "QUARTO_JULIA") || (ENV["QUARTO_JULIA"] = first(Base.julia_cmd().exec))
    fontvars = String[]
    if has_latex
        fontvars, fonts = pdf_fonts()
        println("PDF fonts: ", fonts)
    else
        @warn "lualatex not found; rendering Markdown and HTML only (skipping PDF)"
    end
    (NO_EXECUTE || NO_INSTANTIATE) ||
        run(`$(Base.julia_cmd()) --project=$VIG -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'`)
    expected_exts = has_latex ? (".md", ".html", ".pdf") : (".md", ".html")
    total = @elapsed for d in vignette_dirs()
        t = render(d, fontvars, has_latex)
        println(
            rpad(d, 48),
            join(
                (
                    "$k $(round(t[k]; digits = 1)) s"
                        for k in ("md", "html", "pdf")
                        if haskey(t, k)
                ), ", "
            )
        )
        for ext in expected_exts
            isfile(joinpath(VIG, d, d * ext)) || error("$d$ext was not written")
        end
    end
    println(
        "rendered ", length(vignette_dirs()), " vignette(s) in ",
        round(total; digits = 1), " s"
    )
    return nothing
end

main()
