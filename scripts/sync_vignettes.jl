# Copy rendered vignettes (vignettes/NN_name/NN_name.md + NN_name_files/) into
# docs/src/tutorials/ as pure Documenter Markdown (zero raw HTML tags, zero bogus <ol>).
#
#   julia +1.13 scripts/sync_vignettes.jl          # sync
#   julia +1.13 scripts/sync_vignettes.jl --check  # exit 1 if docs/src/tutorials is stale
const ROOT = normpath(joinpath(@__DIR__, ".."))
const VIG = joinpath(ROOT, "vignettes")
const OUT = joinpath(ROOT, "docs", "src", "tutorials")
const CHECK = "--check" in ARGS

function vignette_dirs()
    return sort(
        filter(readdir(VIG)) do d
            return occursin(r"^\d+_", d) && isfile(joinpath(VIG, d, d * ".md"))
        end
    )
end

function files_under(dir)
    out = Dict{String, Vector{UInt8}}()
    isdir(dir) || return out
    for (root, _, files) in walkdir(dir), f in files
        p = joinpath(root, f)
        out[relpath(p, dir)] = read(p)
    end
    return out
end

function rewrite_sibling_links(text::AbstractString)
    return replace(text, r"\]\(\.\./(\d+_[A-Za-z0-9_]+)/\1\.(md|qmd)\)" => s"](\1.md)")
end

function fix_continuation_lists(text::AbstractString)
    lines = collect(eachline(IOBuffer(text); keep = true))
    isempty(lines) && return String(text)
    out = String[]
    for line in lines
        line_clean = chomp(line)
        m = match(r"^([ \t]*)(\d+)([.)])(?:[ \t]+|$)", line_clean)
        if m !== nothing && !isempty(out)
            indent, num, delim = m.captures[1], m.captures[2], m.captures[3]
            prev_clean = chomp(out[end])
            mp = match(r"^([ \t]*)(.*)$", prev_clean)
            pindent, pbody = mp.captures[1], mp.captures[2]
            is_plain_prev = !isempty(strip(pbody)) &&
                !occursin(
                r"^(?:#|\||>|[-*+][ \t]|\d+[.)](?:[ \t]|$)|<div\b|</div>|```|~~~|---|\*\*\*|___)",
                pbody,
            )
            same_indent = indent == pindent && is_plain_prev
            mbul = match(r"^([ \t]*[-*+][ \t]+)", prev_clean)
            bullet_cont = mbul !== nothing &&
                length(indent) == length(mbul.captures[1]) &&
                (num != "1" || delim == ")")
            is_intro_list = endswith(rstrip(prev_clean), ':') && num == "1"
            if (same_indent || bullet_cont) && !is_intro_list
                out[end] = prev_clean * " " * lstrip(line)
                continue
            end
        end
        push!(out, line)
    end
    return join(out)
end

function format_csl_references_markdown(text::AbstractString)
    s = replace(
        text,
        r"<div\b[^>]*\bclass=\"[^\"]*\bcsl-entry\b[^\"]*\"[^>]*>(.*?)</div>"s => function (blk)
            m = match(
                r"^<div\b[^>]*\bclass=\"[^\"]*\bcsl-entry\b[^\"]*\"[^>]*>(.*?)</div>$"s,
                blk,
            )
            unwrapped = replace(strip(m.captures[1]), r"[ \t]*\r?\n[ \t]*" => " ")
            return "- " * unwrapped * "\n"
        end,
    )
    mrefs = match(r"^[ \t]*<div\b[^>]*\bid=\"refs\"[^>]*>[ \t]*$"m, s)
    if mrefs !== nothing
        before = rstrip(s[1:prevind(s, mrefs.offset)])
        last_line = isempty(before) ? "" : last(split(before, '\n'))
        prefix = occursin(r"^#{1,6}[ \t]+References\b"i, last_line) ? "" : "## References\n\n"
        end_idx = mrefs.offset + lastindex(mrefs.match) - 1
        after = end_idx < lastindex(s) ? s[nextind(s, end_idx):end] : ""
        lead = isempty(before) ? (mrefs.offset > 1 ? "\n" : "") : before * "\n\n"
        s = lead * prefix * lstrip(after, ['\r', '\n'])
    end
    s = replace(s, r"^[ \t]*(?:<div\b[^>]*>|</div>)[ \t]*\r?\n?"m => "")
    s = replace(s, r"<img\s+src=\"([^\"]+)\"[^>]*/>"s => s"![](\1)")
    return s
end

function documenter_markdown(text::AbstractString)
    out = IOBuffer()
    prose = IOBuffer()
    function flush_prose()
        s = String(take!(prose))
        s = replace(s, r"</?span\b[^>]*>" => "")
        s = format_csl_references_markdown(s)
        s = fix_continuation_lists(s)
        return print(out, s)
    end
    fence = ""
    for line in eachline(IOBuffer(text); keep = true)
        m = match(r"^[ \t]*(`{3,}|~{3,})", line)
        if isempty(fence)
            if m === nothing
                print(prose, line)
            else
                flush_prose()
                fence = m.captures[1]
                print(out, line)
            end
        else
            print(out, line)
            if m !== nothing && strip(line) == m.captures[1] &&
                    first(m.captures[1]) == first(fence) &&
                    length(m.captures[1]) >= length(fence)
                fence = ""
            end
        end
    end
    flush_prose()
    return String(take!(out))
end

tutorial_markdown(text::AbstractString) = documenter_markdown(rewrite_sibling_links(text))

stale = String[]
expected = Set{String}()
for d in vignette_dirs()
    md_src = joinpath(VIG, d, d * ".md")
    md_dst = joinpath(OUT, d * ".md")
    fig_src = joinpath(VIG, d, d * "_files")
    fig_dst = joinpath(OUT, d * "_files")
    push!(expected, d * ".md")
    isdir(fig_src) && push!(expected, d * "_files")
    if CHECK
        expected_md = tutorial_markdown(read(md_src, String))
        (isfile(md_dst) && read(md_dst, String) == expected_md) || push!(stale, d * ".md")
        files_under(fig_src) == files_under(fig_dst) || push!(stale, d * "_files/")
    else
        mkpath(OUT)
        write(md_dst, tutorial_markdown(read(md_src, String)))
        rm(fig_dst; recursive = true, force = true)
        isdir(fig_src) && cp(fig_src, fig_dst)
    end
end
if isdir(OUT)
    for f in readdir(OUT)
        f == ".gitkeep" && continue
        f in expected && continue
        if CHECK
            push!(stale, "orphan: " * f)
        else
            rm(joinpath(OUT, f); recursive = true, force = true)
        end
    end
end
if CHECK
    if isempty(stale)
        println("docs/src/tutorials is up to date")
    else
        println("docs/src/tutorials is stale; run `julia +1.13 scripts/sync_vignettes.jl`:")
        foreach(s -> println("  ", s), stale)
        exit(1)
    end
else
    println("synced ", length(expected), " item(s) into docs/src/tutorials")
end
