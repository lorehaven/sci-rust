"""Reads the JSON that `cargo +nightly rustdoc -- -Z unstable-options --output-format json` writes, and renders what the
reference pages need: public paths of items, signatures as Rust source text, documentation text for Markdown.

Used by scripts/gen-docs.py. No third-party modules."""
import json
import re


def last(path):
    return path.split("::")[-1]


class Crate:
    def __init__(self, json_path):
        with open(json_path) as f:
            d = json.load(f)
        self.index = d["index"]
        self.paths = d["paths"]
        self.root = str(d["root"])
        self.name = self.index[self.root]["name"]

    def item(self, i):
        return self.index.get(str(i))

    # ------------------------------------------------------------------------------------------------- public paths

    def exports(self):
        """{item id: [public path, ...]} for everything reachable from the crate root through public modules and `pub use`."""
        out = {}
        seen = set()

        def add(i, path):
            out.setdefault(str(i), [])
            p = "::".join(path)
            if p not in out[str(i)]:
                out[str(i)].append(p)

        def visit(mid, path):
            if (mid, tuple(path)) in seen:
                return
            seen.add((mid, tuple(path)))
            mod = self.item(mid)
            for cid in mod["inner"]["module"]["items"]:
                it = self.item(cid)
                if it is None:
                    continue
                kind = next(iter(it["inner"]))
                if kind == "use":
                    if it["visibility"] != "public":
                        continue
                    u = it["inner"]["use"]
                    target = self.item(u["id"]) if u.get("id") is not None else None
                    if target is None:
                        continue
                    tkind = next(iter(target["inner"]))
                    if u["is_glob"]:
                        if tkind == "module":
                            visit(str(u["id"]), path)
                        continue
                    if tkind == "module":
                        add(u["id"], path + [u["name"]])
                        visit(str(u["id"]), path + [u["name"]])
                    else:
                        add(u["id"], path + [u["name"]])
                elif it["visibility"] == "public" and it.get("name"):
                    add(cid, path + [it["name"]])
                    if kind == "module":
                        visit(str(cid), path + [it["name"]])

        visit(self.root, [self.name])
        return out

    # ----------------------------------------------------------------------------------------------------- types

    def ty(self, t):
        if t is None:
            return "()"
        k = next(iter(t))
        v = t[k]
        if k == "primitive":
            return v
        if k == "generic":
            return v
        if k == "resolved_path":
            return last(v["path"]) + self.generic_args(v.get("args"))
        if k == "borrowed_ref":
            lt = f"'{v['lifetime'].lstrip(chr(39))} " if v.get("lifetime") and v["lifetime"] != "'_" else ""
            return "&" + lt + ("mut " if v["is_mutable"] else "") + self.ty(v["type"])
        if k == "raw_pointer":
            return "*" + ("mut " if v["is_mutable"] else "const ") + self.ty(v["type"])
        if k == "slice":
            return f"[{self.ty(v)}]"
        if k == "array":
            return f"[{self.ty(v['type'])}; {v['len']}]"
        if k == "tuple":
            return "(" + ", ".join(self.ty(x) for x in v) + ("," if len(v) == 1 else "") + ")"
        if k == "impl_trait":
            return "impl " + self.bounds(v)
        if k == "dyn_trait":
            parts = [self.trait_ref(x["trait"]) for x in v["traits"]]
            if v.get("lifetime"):
                parts.append(v["lifetime"])
            return "dyn " + " + ".join(parts)
        if k == "function_pointer":
            sig = v["sig"]
            ins = ", ".join(self.ty(x[1]) for x in sig["inputs"])
            out = f" -> {self.ty(sig['output'])}" if sig.get("output") else ""
            return f"fn({ins}){out}"
        if k == "qualified_path":
            base = self.ty(v["self_type"])
            return f"{base}::{v['name']}"
        if k == "infer":
            return "_"
        return f"<{k}>"

    def generic_args(self, args):
        if not args:
            return ""
        if "angle_bracketed" in args:
            a = args["angle_bracketed"]
            parts = []
            for x in a["args"]:
                if "type" in x:
                    parts.append(self.ty(x["type"]))
                elif "lifetime" in x:
                    if x["lifetime"] != "'_":
                        parts.append(x["lifetime"])
                elif "const" in x:
                    parts.append(str(x["const"].get("expr", "_")))
                else:
                    parts.append("_")
            for c in a["constraints"]:
                b = c["binding"]
                if "equality" in b:
                    eq = b["equality"]
                    parts.append(f"{c['name']} = {self.ty(eq['type']) if 'type' in eq else eq}")
                elif "constraint" in b:
                    parts.append(f"{c['name']}: {self.bounds(b['constraint'])}")
            return "<" + ", ".join(parts) + ">" if parts else ""
        if "parenthesized" in args:
            p = args["parenthesized"]
            ins = ", ".join(self.ty(x) for x in p["inputs"])
            out = f" -> {self.ty(p['output'])}" if p.get("output") else ""
            return f"({ins}){out}"
        return ""

    def trait_ref(self, tr):
        return last(tr["path"]) + self.generic_args(tr.get("args"))

    def bounds(self, bs):
        parts = []
        for b in bs:
            if "trait_bound" in b:
                tb = b["trait_bound"]
                mod = {"none": "", "maybe": "?", "maybe_const": "~const "}.get(tb.get("modifier", "none"), "")
                hr = ""
                if tb.get("generic_params"):
                    hr = "for<" + ", ".join(p["name"] for p in tb["generic_params"]) + "> "
                parts.append(hr + mod + self.trait_ref(tb["trait"]))
            elif "outlives" in b:
                parts.append(b["outlives"])
            elif "use" in b:
                parts.append("use<..>")
        return " + ".join(parts)

    # -------------------------------------------------------------------------------------------------- generics

    def generic_params(self, g, skip_synthetic=True):
        parts = []
        for p in g["params"]:
            kind = p["kind"]
            if "lifetime" in kind:
                outl = kind["lifetime"].get("outlives") or []
                parts.append(p["name"] + (": " + " + ".join(outl) if outl else ""))
            elif "type" in kind:
                t = kind["type"]
                if t.get("is_synthetic") and skip_synthetic:
                    continue
                s = p["name"]
                if t["bounds"]:
                    s += ": " + self.bounds(t["bounds"])
                if t.get("default"):
                    s += " = " + self.ty(t["default"])
                parts.append(s)
            elif "const" in kind:
                c = kind["const"]
                parts.append(f"const {p['name']}: {self.ty(c['type'])}")
        return "<" + ", ".join(parts) + ">" if parts else ""

    def where_clause(self, g, indent="    "):
        preds = []
        synthetic = {p["name"] for p in g["params"] if "type" in p["kind"] and p["kind"]["type"].get("is_synthetic")}
        for w in g["where_predicates"]:
            if "bound_predicate" in w:
                bp = w["bound_predicate"]
                lhs = self.ty(bp["type"])
                if lhs in synthetic:
                    continue
                hr = ""
                if bp.get("generic_params"):
                    hr = "for<" + ", ".join(p["name"] for p in bp["generic_params"]) + "> "
                preds.append(f"{hr}{lhs}: {self.bounds(bp['bounds'])}")
            elif "lifetime_predicate" in w:
                lp = w["lifetime_predicate"]
                preds.append(f"{lp['lifetime']}: {' + '.join(lp['outlives'])}")
            elif "eq_predicate" in w:
                ep = w["eq_predicate"]
                preds.append(f"{self.ty(ep['lhs'])} == {self.ty(ep['rhs'])}")
        if not preds:
            return ""
        return "\nwhere\n" + "".join(f"{indent}{p},\n" for p in preds).rstrip("\n")

    # ------------------------------------------------------------------------------------------------ signatures

    def fn_sig(self, it, vis=True, name=None):
        f = it["inner"]["function"]
        h = f["header"]
        sig = f["sig"]
        mods = ("pub " if vis and it["visibility"] == "public" else "") + ("const " if h["is_const"] else "") + (
            "async " if h["is_async"] else "") + ("unsafe " if h["is_unsafe"] else "")
        params = []
        for pname, pty in sig["inputs"]:
            if pname == "self":
                params.append(self.self_param(pty))
            else:
                params.append(f"{pname}: {self.ty(pty)}")
        gp = self.generic_params(f["generics"])
        out = f" -> {self.ty(sig['output'])}" if sig.get("output") else ""
        head = f"{mods}fn {name or it['name']}{gp}("
        one = head + ", ".join(params) + ")" + out
        wh = self.where_clause(f["generics"])
        if len(one) > 110 and params:
            body = "".join(f"    {p},\n" for p in params)
            one = head + "\n" + body + ")" + out
        return one + wh

    def self_param(self, t):
        k = next(iter(t))
        if k == "generic" and t[k] == "Self":
            return "self"
        if k == "borrowed_ref" and t[k]["type"].get("generic") == "Self":
            return "&mut self" if t[k]["is_mutable"] else "&self"
        return "self: " + self.ty(t)

    def impl_header(self, imp):
        i = imp["inner"]["impl"]
        gp = self.generic_params(i["generics"])
        tr = ""
        if i.get("trait"):
            tr = ("!" if i["is_negative"] else "") + self.trait_ref(i["trait"]) + " for "
        return f"impl{gp} {tr}{self.ty(i['for'])}{self.where_clause(i['generics'])}"

    def struct_sig(self, it):
        s = it["inner"]["struct"]
        gp = self.generic_params(s["generics"])
        wh = self.where_clause(s["generics"])
        kind = s["kind"]
        if kind == "unit":
            return f"pub struct {it['name']}{gp}{wh};"
        if "tuple" in kind:
            fields = []
            for fid in kind["tuple"]:
                if fid is None:
                    fields.append("_")
                else:
                    fi = self.item(fid)
                    fields.append(("pub " if fi["visibility"] == "public" else "") + self.ty(fi["inner"]["struct_field"]))
            return f"pub struct {it['name']}{gp}({', '.join(fields)}){wh};"
        fields = []
        for fid in kind["plain"]["fields"]:
            fi = self.item(fid)
            fields.append((fi["name"], self.ty(fi["inner"]["struct_field"]), fi.get("docs")))
        body = "".join(f"    pub {n}: {t},\n" for n, t, _ in fields)
        if kind["plain"].get("has_stripped_fields"):
            body += "    // private fields\n"
        return f"pub struct {it['name']}{gp}{wh} {{\n{body}}}" if body else f"pub struct {it['name']}{gp}{wh} {{}}"

    def enum_sig(self, it):
        e = it["inner"]["enum"]
        gp = self.generic_params(e["generics"])
        lines = []
        for vid in e["variants"]:
            v = self.item(vid)
            vk = v["inner"]["variant"]["kind"]
            if vk == "plain":
                lines.append(f"    {v['name']},")
            elif "tuple" in vk:
                fs = ", ".join("_" if f is None else self.ty(self.item(f)["inner"]["struct_field"]) for f in vk["tuple"])
                lines.append(f"    {v['name']}({fs}),")
            else:
                fs = ", ".join(f"{self.item(f)['name']}: {self.ty(self.item(f)['inner']['struct_field'])}" for f in vk["struct"]["fields"])
                lines.append(f"    {v['name']} {{ {fs} }},")
        return f"pub enum {it['name']}{gp} {{\n" + "\n".join(lines) + "\n}"

    def trait_sig(self, it):
        t = it["inner"]["trait"]
        gp = self.generic_params(t["generics"])
        sup = ": " + self.bounds(t["bounds"]) if t["bounds"] else ""
        unsafe = "unsafe " if t["is_unsafe"] else ""
        return f"pub {unsafe}trait {it['name']}{gp}{sup}{self.where_clause(t['generics'])}"

    def alias_sig(self, it):
        a = it["inner"]["type_alias"]
        return f"pub type {it['name']}{self.generic_params(a['generics'])} = {self.ty(a['type'])};"

    def const_sig(self, it):
        c = it["inner"]["constant"]
        val = c["const"].get("expr") or c["const"].get("value") or ""
        return f"pub const {it['name']}: {self.ty(c['type'])} = {val};"


# --------------------------------------------------------------------------------------------------- doc text

FENCE = re.compile(r"^(\s*)```(.*)$")
LINK = re.compile(r"\[(`[^`\]]+`)\](?!\(|\[|:)")
REFDEF = re.compile(r"^\[[^\]]+\]:\s+\S+\s*$")


def clean_doc(text, shift=0):
    """rustdoc Markdown to book Markdown: headings moved down by `shift`, intra-doc links turned into code, code fences given a
    language, hidden doctest lines (`# use ..`) removed."""
    if not text:
        return ""
    out = []
    in_code = False
    lang_is_rust = False
    for line in text.split("\n"):
        m = FENCE.match(line)
        if m:
            if not in_code:
                in_code = True
                tag = m.group(2).strip()
                words = [w for w in re.split(r"[,\s]+", tag) if w]
                rust_markers = {"", "no_run", "ignore", "should_panic", "compile_fail", "rust", "edition2021", "edition2024"}
                lang_is_rust = all(w in rust_markers or w.startswith("E0") for w in words)
                out.append(m.group(1) + "```" + ("rust" if lang_is_rust else (words[0] if words else "text")))
            else:
                in_code = False
                out.append(m.group(1) + "```")
            continue
        if in_code:
            if lang_is_rust and (line.startswith("# ") or line.strip() == "#"):
                continue
            out.append(line)
            continue
        if REFDEF.match(line):
            continue
        h = re.match(r"^(#{1,6})\s+(.*)$", line)
        if h:
            level = min(6, len(h.group(1)) + shift)
            line = "#" * level + " " + h.group(2)
        line = LINK.sub(lambda mm: mm.group(1).replace("`crate::", "`").replace("`super::", "`"), line)
        out.append(line)
    return "\n".join(out).strip("\n")
