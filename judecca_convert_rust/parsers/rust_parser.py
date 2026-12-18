"""Rust -> JIR recursive-descent frontend."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from ..ir import (
    ArrayDecl,
    ArrayLit,
    Assign,
    AugAssign,
    BinOp,
    BoolLit,
    Break,
    Call,
    ConstDecl,
    Continue,
    ConvertOptions,
    EnumDef,
    Expr,
    ExprStmt,
    FieldAccess,
    FieldAssign,
    FloatLit,
    ForRange,
    FuncDecl,
    If,
    IfExpr,
    Index,
    IndexAssign,
    IntLit,
    Module,
    Param,
    Print,
    Return,
    Stmt,
    StrLit,
    StructDef,
    StructLit,
    Switch,
    UnaryOp,
    Var,
    VarDecl,
    While,
)
from .lexer_base import TokenStream, parse_int_literal, tokenize


class RustParser:
    def __init__(self, source: str, options: ConvertOptions):
        self.opts = options
        self.mod = Module(source_lang="rust", word_width=options.word_width)
        self.ts = TokenStream(tokenize(source, nested_block_comments=True))
        self.struct_names: set[str] = set()
        self.impl_methods: Dict[str, set[str]] = {}
        self.var_types: Dict[str, str] = {}
        self.current_impl: Optional[str] = None

    def parse(self) -> Module:
        while not self.ts.eof():
            self._parse_item()
        return self.mod

    def _skip_attributes(self) -> None:
        while self.ts.at("#"):
            self.ts.bump()
            self.ts.match("!")
            if self.ts.at("["):
                self.ts.skip_balanced("[", "]")

    def _skip_visibility(self) -> None:
        if self.ts.match("pub"):
            if self.ts.at("("):
                self.ts.skip_balanced("(", ")")
        while self.ts.at_any(("async", "unsafe", "extern")):
            self.ts.bump()
            if self.ts.cur().kind == "STR":
                self.ts.bump()

    def _skip_type(self) -> str:
        """Consume a Rust type annotation and return its base identifier."""
        while self.ts.at_any(("&", "*")):
            self.ts.bump()
            if self.ts.at("'"):
                self.ts.bump()
                if self.ts.cur().kind == "IDENT":
                    self.ts.bump()
            self.ts.match("mut")
            self.ts.match("const")
        if self.ts.at("["):
            self.ts.skip_balanced("[", "]")
            return "array"
        if self.ts.at("("):
            self.ts.skip_balanced("(", ")")
            return "tuple"
        base = "word"
        if self.ts.cur().kind == "IDENT":
            base = self.ts.bump().text
            while self.ts.match("::") and self.ts.cur().kind == "IDENT":
                base = self.ts.bump().text
            if self.ts.at("<"):
                self.ts.skip_generic_args()
        return base

    def _parse_item(self) -> None:
        self._skip_attributes()
        if self.ts.match(";"):
            return
        self._skip_visibility()

        if self.ts.match("use") or self.ts.match("type"):
            while not self.ts.eof() and not self.ts.match(";"):
                self.ts.bump()
            return

        if self.ts.match("mod"):
            if self.ts.cur().kind == "IDENT":
                self.ts.bump()
            if self.ts.match("{"):
                while not self.ts.eof() and not self.ts.at("}"):
                    self._parse_item()
                self.ts.match("}")
            else:
                self.ts.match(";")
            return

        if self.ts.match("const"):
            if self.ts.at("fn"):
                self._parse_fn()
                return
            self._parse_const()
            return

        if self.ts.match("static"):
            self.ts.match("mut")
            self._parse_const()
            return

        if self.ts.match("struct"):
            self._parse_struct()
            return

        if self.ts.match("enum"):
            self._parse_enum()
            return

        if self.ts.match("impl"):
            self._parse_impl()
            return

        if self.ts.at("fn"):
            self._parse_fn()
            return

        if self.ts.match("trait"):
            if self.ts.cur().kind == "IDENT":
                self.ts.bump()
            self.ts.skip_generic_args()
            while not self.ts.eof() and not self.ts.at("{"):
                self.ts.bump()
            self.ts.skip_balanced("{", "}")
            return

        # Skip unrecognized token to avoid infinite loop
        self.ts.bump()

    def _parse_const(self) -> None:
        if self.ts.cur().kind != "IDENT":
            return
        name = self.ts.bump().text
        if self.ts.match(":"):
            self._skip_type()
        val: Expr = IntLit(0)
        if self.ts.match("="):
            val = self._expr()
        self.ts.match(";")
        self.mod.consts.append(ConstDecl(name, val))

    def _parse_struct(self) -> None:
        if self.ts.cur().kind != "IDENT":
            return
        name = self.ts.bump().text
        self.struct_names.add(name)
        self.impl_methods.setdefault(name, set())
        self.ts.skip_generic_args()
        fields: List[Tuple[str, str]] = []
        if self.ts.match("{"):
            while not self.ts.eof() and not self.ts.at("}"):
                self._skip_attributes()
                self._skip_visibility()
                if self.ts.cur().kind == "IDENT":
                    fname = self.ts.bump().text
                    fty = "word"
                    if self.ts.match(":"):
                        fty = self._skip_type()
                    fields.append((fname, fty))
                    self.ts.match(",")
                else:
                    self.ts.bump()
            self.ts.match("}")
        elif self.ts.at("("):
            self.ts.skip_balanced("(", ")")
            self.ts.match(";")
        else:
            self.ts.match(";")
        if fields:
            self.mod.structs.append(StructDef(name, fields))

    def _parse_enum(self) -> None:
        if self.ts.cur().kind != "IDENT":
            return
        name = self.ts.bump().text
        self.ts.skip_generic_args()
        variants: List[Tuple[str, int]] = []
        if self.ts.match("{"):
            next_val = 0
            while not self.ts.eof() and not self.ts.at("}"):
                self._skip_attributes()
                if self.ts.cur().kind == "IDENT":
                    vname = self.ts.bump().text
                    if self.ts.at("("):
                        self.ts.skip_balanced("(", ")")
                    elif self.ts.at("{"):
                        self.ts.skip_balanced("{", "}")
                    if self.ts.match("="):
                        ex = self._expr()
                        if isinstance(ex, IntLit):
                            next_val = ex.value
                    variants.append((vname, next_val))
                    next_val += 1
                    self.ts.match(",")
                else:
                    self.ts.bump()
            self.ts.match("}")
        self.mod.enums.append(EnumDef(name, variants))

    def _parse_impl(self) -> None:
        self.ts.skip_generic_args()
        target = self._skip_type()
        if self.ts.match("for"):
            target = self._skip_type()
        if self.ts.match("where"):
            while not self.ts.eof() and not self.ts.at("{"):
                self.ts.bump()
        self.impl_methods.setdefault(target, set())
        prev_impl = self.current_impl
        self.current_impl = target
        if self.ts.match("{"):
            while not self.ts.eof() and not self.ts.at("}"):
                self._skip_attributes()
                self._skip_visibility()
                if self.ts.at("const") and self.ts.peek().text == "fn":
                    self.ts.bump()
                if self.ts.at("fn"):
                    self._parse_fn(impl_target=target)
                elif self.ts.match("const"):
                    self._parse_const()
                else:
                    self.ts.bump()
            self.ts.match("}")
        self.current_impl = prev_impl

    def _parse_fn(self, impl_target: Optional[str] = None) -> None:
        self.ts.expect("fn")
        if self.ts.cur().kind != "IDENT":
            return
        raw_name = self.ts.bump().text
        self.ts.skip_generic_args()

        prev_vt = self.var_types
        self.var_types = {}
        params: List[Param] = []
        has_self = False

        self.ts.expect("(")
        while not self.ts.eof() and not self.ts.at(")"):
            # Handle `&self`, `&mut self`, `mut self`, `self`
            if self.ts.at("&"):
                self.ts.bump()
                self.ts.match("mut")
                if self.ts.match("self"):
                    has_self = True
                    if impl_target:
                        params.append(Param("self", impl_target))
                        self.var_types["self"] = impl_target
                    self.ts.match(",")
                    continue
            self.ts.match("mut")
            if self.ts.match("self"):
                has_self = True
                if impl_target:
                    params.append(Param("self", impl_target))
                    self.var_types["self"] = impl_target
                self.ts.match(",")
                continue
            if self.ts.cur().kind == "IDENT":
                pname = self.ts.bump().text
                pty = "word"
                if self.ts.match(":"):
                    pty = self._skip_type()
                self.var_types[pname] = pty
                params.append(Param(pname, pty if pty in self.struct_names else "word"))
            if not self.ts.match(","):
                break
        self.ts.expect(")")

        is_void = True
        if self.ts.match("->"):
            rty = self._skip_type()
            is_void = rty in ("tuple", "()")

        if self.ts.match("where"):
            while not self.ts.eof() and not self.ts.at("{"):
                self.ts.bump()

        if impl_target and has_self:
            self.impl_methods.setdefault(impl_target, set()).add(raw_name)

        fname = f"{impl_target}_{raw_name}" if impl_target else raw_name
        body = self._parse_block(is_fn_body=True, expects_value=not is_void)
        self.var_types = prev_vt
        self.mod.functions.append(FuncDecl(name=fname, params=params, return_type="word", body=body, is_void=is_void))

    def _parse_block(self, is_fn_body: bool = False, expects_value: bool = False) -> List[Stmt]:
        stmts: List[Stmt] = []
        self.ts.expect("{")
        while not self.ts.eof() and not self.ts.at("}"):
            stmt_list, had_semi, trailing_expr = self._parse_stmt_ex()
            if (
                is_fn_body
                and expects_value
                and self.ts.at("}")
                and not had_semi
                and trailing_expr is not None
            ):
                stmts.append(Return(trailing_expr))
            else:
                stmts.extend(stmt_list)
        self.ts.match("}")
        return stmts

    def _parse_stmt_ex(self) -> Tuple[List[Stmt], bool, Optional[Expr]]:
        if self.ts.match(";"):
            return [], True, None

        if self.ts.match("let"):
            mut = self.ts.match("mut")
            name = self.ts.bump().text if self.ts.cur().kind == "IDENT" else "_anon"
            ty = "word"
            if self.ts.match(":"):
                ty = self._skip_type()
            init: Expr = IntLit(0)
            if self.ts.match("="):
                init = self._expr()
            self.ts.match(";")
            if isinstance(init, StructLit):
                self.var_types[name] = init.struct_name
            elif ty in self.struct_names:
                self.var_types[name] = ty
            if isinstance(init, ArrayLit):
                return [ArrayDecl(name, init.elements, len(init.elements))], True, None
            return [VarDecl(name, init, mutable=mut or True)], True, None

        if self.ts.match("const"):
            name = self.ts.bump().text if self.ts.cur().kind == "IDENT" else "_c"
            if self.ts.match(":"):
                self._skip_type()
            val: Expr = IntLit(0)
            if self.ts.match("="):
                val = self._expr()
            self.ts.match(";")
            return [VarDecl(name, val, mutable=False)], True, None

        if self.ts.match("return"):
            if self.ts.at(";") or self.ts.at("}"):
                self.ts.match(";")
                return [Return(IntLit(0))], True, None
            ex = self._expr()
            self.ts.match(";")
            return [Return(ex)], True, None

        if self.ts.match("break"):
            if not self.ts.at(";") and not self.ts.at("}"):
                self._expr()
            self.ts.match(";")
            return [Break()], True, None

        if self.ts.match("continue"):
            self.ts.match(";")
            return [Continue()], True, None

        if self.ts.at("if"):
            if_stmt = self._parse_if_stmt()
            had_semi = self.ts.match(";")
            return [if_stmt], had_semi, None

        if self.ts.match("while"):
            cond = self._expr(allow_struct_lit=False)
            body = self._parse_block()
            return [While(cond=cond, body=body)], True, None

        if self.ts.match("loop"):
            body = self._parse_block()
            return [While(cond=BoolLit(True), body=body)], True, None

        if self.ts.match("for"):
            var = self.ts.bump().text if self.ts.cur().kind == "IDENT" else "_i"
            self.ts.expect("in")
            start = self._expr(allow_struct_lit=False)
            inclusive = False
            if self.ts.match("..="):
                inclusive = True
                end = self._expr(allow_struct_lit=False)
            elif self.ts.match(".."):
                end = self._expr(allow_struct_lit=False)
            else:
                end = start
                start = IntLit(0)
            body = self._parse_block()
            return [ForRange(var=var, start=start, end=end, inclusive=inclusive, body=body)], True, None

        if self.ts.at("match"):
            sw = self._parse_match_stmt()
            had_semi = self.ts.match(";")
            return [sw], had_semi, None

        # Expression or assignment
        lhs = self._expr()
        if self.ts.match("="):
            rhs = self._expr()
            self.ts.match(";")
            if isinstance(lhs, Var):
                return [Assign(lhs.name, rhs)], True, None
            if isinstance(lhs, Index) and isinstance(lhs.target, Var):
                return [IndexAssign(lhs.target.name, lhs.index, rhs)], True, None
            if isinstance(lhs, FieldAccess) and isinstance(lhs.target, Var):
                return [FieldAssign(lhs.target.name, lhs.field_name, rhs)], True, None
            return [ExprStmt(rhs)], True, None

        aug_ops = {
            "+=": "+", "-=": "-", "*=": "*", "/=": "/", "%=": "%",
            "&=": "&", "|=": "|", "^=": "^", "<<=": "<<", ">>=": ">>",
        }
        if self.ts.cur().text in aug_ops:
            op = aug_ops[self.ts.bump().text]
            rhs = self._expr()
            self.ts.match(";")
            if isinstance(lhs, Var):
                return [AugAssign(lhs.name, op, rhs)], True, None
            if isinstance(lhs, FieldAccess) and isinstance(lhs.target, Var):
                return [FieldAssign(lhs.target.name, lhs.field_name, BinOp(op, lhs, rhs))], True, None
            if isinstance(lhs, Index) and isinstance(lhs.target, Var):
                return [IndexAssign(lhs.target.name, lhs.index, BinOp(op, lhs, rhs))], True, None
            return [], True, None

        had_semi = self.ts.match(";")
        # println! / print! / dbg!
        if isinstance(lhs, Call) and lhs.callee in ("_rust_println", "_rust_print"):
            if not lhs.args:
                return [Print(IntLit(0))], True, None
            return [Print(a) for a in lhs.args], True, None

        return [ExprStmt(lhs)], had_semi, (None if had_semi else lhs)

    def _parse_if_stmt(self) -> If:
        self.ts.expect("if")
        cond = self._expr(allow_struct_lit=False)
        then_b = self._parse_block()
        elifs: List[Tuple[Expr, List[Stmt]]] = []
        else_b: List[Stmt] = []
        while self.ts.match("else"):
            if self.ts.match("if"):
                ec = self._expr(allow_struct_lit=False)
                eb = self._parse_block()
                elifs.append((ec, eb))
            else:
                else_b = self._parse_block()
                break
        return If(cond=cond, then_body=then_b, elifs=elifs, else_body=else_b)

    def _parse_match_stmt(self) -> Switch:
        self.ts.expect("match")
        subj = self._expr(allow_struct_lit=False)
        cases: List[Tuple[List[Expr], List[Stmt]]] = []
        default_b: List[Stmt] = []
        self.ts.expect("{")
        while not self.ts.eof() and not self.ts.at("}"):
            is_wild = False
            pats: List[Expr] = []
            while True:
                if self.ts.match("_"):
                    is_wild = True
                else:
                    pats.append(self._expr(allow_struct_lit=False))
                if not self.ts.match("|"):
                    break
            self.ts.expect("=>")
            if self.ts.at("{"):
                arm_body = self._parse_block()
            else:
                # Could be `return x` or an expression
                if self.ts.match("return"):
                    arm_body = [Return(self._expr())]
                else:
                    arm_body = [Return(self._expr())]
            self.ts.match(",")
            if is_wild:
                default_b = arm_body
            else:
                cases.append((pats, arm_body))
        self.ts.match("}")
        return Switch(expr=subj, cases=cases, default_body=default_b)

    # --- Expressions ---

    def _expr(self, allow_struct_lit: bool = True) -> Expr:
        if self.ts.at("if"):
            return self._parse_if_expr()
        return self._logor(allow_struct_lit)

    def _parse_if_expr(self) -> Expr:
        self.ts.expect("if")
        cond = self._expr(allow_struct_lit=False)
        self.ts.expect("{")
        then_ex = self._expr()
        self.ts.match(";")
        self.ts.expect("}")
        else_ex: Expr = IntLit(0)
        if self.ts.match("else"):
            if self.ts.at("if"):
                else_ex = self._parse_if_expr()
            else:
                self.ts.expect("{")
                else_ex = self._expr()
                self.ts.match(";")
                self.ts.expect("}")
        return IfExpr(cond, then_ex, else_ex)

    def _logor(self, allow_sl: bool) -> Expr:
        left = self._logand(allow_sl)
        while self.ts.match("||"):
            left = BinOp("||", left, self._logand(allow_sl))
        return left

    def _logand(self, allow_sl: bool) -> Expr:
        left = self._equality(allow_sl)
        while self.ts.match("&&"):
            left = BinOp("&&", left, self._equality(allow_sl))
        return left

    def _equality(self, allow_sl: bool) -> Expr:
        left = self._bitor(allow_sl)
        while self.ts.at_any(("==", "!=", "<", "<=", ">", ">=")):
            op = self.ts.bump().text
            left = BinOp(op, left, self._bitor(allow_sl))
        return left

    def _bitor(self, allow_sl: bool) -> Expr:
        left = self._bitxor(allow_sl)
        while self.ts.match("|"):
            left = BinOp("|", left, self._bitxor(allow_sl))
        return left

    def _bitxor(self, allow_sl: bool) -> Expr:
        left = self._bitand(allow_sl)
        while self.ts.match("^"):
            left = BinOp("^", left, self._bitand(allow_sl))
        return left

    def _bitand(self, allow_sl: bool) -> Expr:
        left = self._shift(allow_sl)
        while self.ts.match("&"):
            left = BinOp("&", left, self._shift(allow_sl))
        return left

    def _shift(self, allow_sl: bool) -> Expr:
        left = self._additive(allow_sl)
        while self.ts.at_any(("<<", ">>")):
            op = self.ts.bump().text
            left = BinOp(op, left, self._additive(allow_sl))
        return left

    def _additive(self, allow_sl: bool) -> Expr:
        left = self._multiplicative(allow_sl)
        while self.ts.at_any(("+", "-")):
            op = self.ts.bump().text
            left = BinOp(op, left, self._multiplicative(allow_sl))
        return left

    def _multiplicative(self, allow_sl: bool) -> Expr:
        left = self._cast(allow_sl)
        while self.ts.at_any(("*", "/", "%")):
            op = self.ts.bump().text
            left = BinOp(op, left, self._cast(allow_sl))
        return left

    def _cast(self, allow_sl: bool) -> Expr:
        expr = self._unary(allow_sl)
        while self.ts.match("as"):
            self._skip_type()
        return expr

    def _unary(self, allow_sl: bool) -> Expr:
        if self.ts.match("!"):
            return UnaryOp("!", self._unary(allow_sl))
        if self.ts.match("-"):
            return UnaryOp("-", self._unary(allow_sl))
        if self.ts.match("&"):
            self.ts.match("mut")
            return self._unary(allow_sl)
        if self.ts.match("*"):
            return self._unary(allow_sl)
        return self._postfix(allow_sl)

    def _postfix(self, allow_sl: bool) -> Expr:
        expr = self._primary(allow_sl)
        while not self.ts.eof():
            if self.ts.match("["):
                idx = self._expr()
                self.ts.expect("]")
                expr = Index(expr, idx)
            elif self.ts.match("."):
                if self.ts.cur().kind == "IDENT":
                    fld = self.ts.bump().text
                    if self.ts.match("("):
                        args = self._call_args()
                        if fld == "abs" and not args:
                            expr = Call("_builtin_abs", [expr])
                        elif fld == "min" and len(args) == 1:
                            expr = Call("_builtin_min", [expr, args[0]])
                        elif fld == "max" and len(args) == 1:
                            expr = Call("_builtin_max", [expr, args[0]])
                        elif fld == "pow" and len(args) == 1:
                            expr = Call("_builtin_pow", [expr, args[0]])
                        elif fld in ("sqrt", "isqrt") and not args:
                            expr = Call("_builtin_sqrt", [expr])
                        elif fld == "len" and not args:
                            expr = Call("_builtin_len", [expr])
                        elif fld in ("wrapping_add", "saturating_add") and len(args) == 1:
                            expr = BinOp("+", expr, args[0])
                        elif fld in ("wrapping_sub", "saturating_sub") and len(args) == 1:
                            expr = BinOp("-", expr, args[0])
                        elif fld in ("wrapping_mul", "saturating_mul") and len(args) == 1:
                            expr = BinOp("*", expr, args[0])
                        elif isinstance(expr, Var):
                            ty = self.var_types.get(expr.name)
                            if ty and fld in self.impl_methods.get(ty, set()):
                                expr = Call(f"{ty}_{fld}", [expr] + args)
                            else:
                                expr = Call(fld, [expr] + args)
                        else:
                            expr = Call(fld, [expr] + args)
                    else:
                        expr = FieldAccess(expr, fld)
            elif self.ts.match("("):
                args = self._call_args()
                if isinstance(expr, Var):
                    expr = Call(expr.name, args)
            else:
                break
        return expr

    def _call_args(self) -> List[Expr]:
        args: List[Expr] = []
        while not self.ts.eof() and not self.ts.at(")"):
            args.append(self._expr())
            if not self.ts.match(","):
                break
        self.ts.expect(")")
        return args

    def _primary(self, allow_sl: bool) -> Expr:
        t = self.ts.cur()
        if t.kind == "INT":
            self.ts.bump()
            v, is_hex = parse_int_literal(t.text)
            return IntLit(v, hex_hint=is_hex)
        if t.kind == "FLOAT":
            self.ts.bump()
            return FloatLit(float(t.text.replace("_", "")))
        if t.kind == "STR":
            self.ts.bump()
            return StrLit(t.text)
        if t.kind == "CHAR":
            self.ts.bump()
            return IntLit(ord(t.text) if t.text else 0)
        if t.text == "true":
            self.ts.bump()
            return BoolLit(True)
        if t.text == "false":
            self.ts.bump()
            return BoolLit(False)
        if t.text == "(":
            self.ts.bump()
            ex = self._expr()
            self.ts.expect(")")
            return ex
        if t.text == "[":
            self.ts.bump()
            elems: List[Expr] = []
            if not self.ts.at("]"):
                first = self._expr()
                if self.ts.match(";"):
                    cnt_ex = self._expr()
                    cnt = cnt_ex.value if isinstance(cnt_ex, IntLit) else 4
                    elems = [first] * max(1, min(cnt, 32))
                else:
                    elems.append(first)
                    while self.ts.match(",") and not self.ts.at("]"):
                        elems.append(self._expr())
            self.ts.expect("]")
            return ArrayLit(elems)

        if t.kind == "IDENT":
            name = self.ts.bump().text
            # Macro invocation: println!(...), vec![...], dbg!(...)
            if self.ts.match("!"):
                if name in ("println", "print", "eprintln", "dbg"):
                    self.ts.expect("(")
                    args = self._call_args()
                    if len(args) >= 2 and isinstance(args[0], StrLit):
                        args = args[1:]
                    return Call("_rust_println", args)
                if name == "vec":
                    if self.ts.match("["):
                        elems = []
                        while not self.ts.eof() and not self.ts.at("]"):
                            elems.append(self._expr())
                            if not self.ts.match(","):
                                break
                        self.ts.expect("]")
                        return ArrayLit(elems)
                # Unknown macro -> skip args
                if self.ts.at("("):
                    self.ts.skip_balanced("(", ")")
                elif self.ts.at("["):
                    self.ts.skip_balanced("[", "]")
                elif self.ts.at("{"):
                    self.ts.skip_balanced("{", "}")
                return IntLit(0)

            # Path: Type::method or Enum::Variant or std::cmp::min
            parts = [name]
            while self.ts.match("::"):
                if self.ts.at("<"):
                    self.ts.skip_generic_args()
                    continue
                if self.ts.cur().kind == "IDENT":
                    parts.append(self.ts.bump().text)
            if len(parts) >= 2:
                if parts[0] == "std" and parts[-1] in ("min", "max"):
                    return Var(f"_builtin_{parts[-1]}")
                if parts[0] == "Self" and self.current_impl:
                    parts[0] = self.current_impl
                joined = "_".join(parts)
                return Var(joined)

            # Struct literal: Point { x: 1, y: 2 }
            if allow_sl and name in self.struct_names and self.ts.at("{"):
                self.ts.bump()
                fields: List[Tuple[str, Expr]] = []
                while not self.ts.eof() and not self.ts.at("}"):
                    if self.ts.cur().kind == "IDENT":
                        fn = self.ts.bump().text
                        if self.ts.match(":"):
                            fv = self._expr()
                        else:
                            fv = Var(fn)
                        fields.append((fn, fv))
                        self.ts.match(",")
                    else:
                        self.ts.bump()
                self.ts.expect("}")
                return StructLit(name, fields)

            return Var(name)

        self.ts.bump()
        return IntLit(0)


def parse_rust(source: str, options: ConvertOptions) -> Module:
    """Parse Rust source into JIR."""
    return RustParser(source, options).parse()
