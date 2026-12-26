//! The constant-fold table: the literals a name holds (strings, or one
//! callable as written), keyed by what the name resolves to rather than
//! how it is spelled: `my $m` in two subs, `our @ISA` in two packages, and
//! `use constant M` in two packages are distinct entries. Reads are
//! positional (the latest write reaching the read), so a post-walk
//! reader sees the value its own site saw, not the walk's last write.
//!
//! Interim: the value lane (`docs/prompt-cfg-tier.md`, `Place` +
//! `JoinFold`) replaces this table. Until then a read sees the latest
//! write in source order, with no branch or loop joins.

use super::*;
use crate::model::builtins::{asks_of_operand, builtin_list_op, Asked};
use crate::model::file_analysis::{Binding, ListOp};
use crate::model::witnesses::ReadPoint;
use crate::model::conventions::{name_match_key, split_qualified, split_qualified_var, PERL_SPELLINGS};

/// What a write folds to: the literal values written into the name.
pub(super) enum Folded<'a> {
    /// The strings the name may hold (one per iteration for a loop binding).
    Strings(Vec<String>),
    /// The one callable written into it, as written: `sub {...}` or
    /// `\&name`. A reader takes it as if written at the read.
    Callable(Node<'a>),
    /// The writes a hash holds the result of, oldest first. Read as pairs
    /// only when asked for (`Builder::resolve_constant_hash`).
    Hash(Vec<HashWrite<'a>>),
}

#[derive(Clone, Copy)]
pub(super) enum HashWrite<'a> {
    /// `%h = LIST`
    List(Node<'a>),
    /// `@h{LIST} = …`, which adds the keys `LIST` names.
    Keys(Node<'a>),
}

/// One pair of a hash. A part the fold can't read is `None`, or lists
/// nothing.
pub(super) struct HashPair {
    pub key: Option<String>,
    /// The names the value lists: `[qw(a b)]`, `\@names`.
    pub names: Vec<(String, Span)>,
}

struct Write<'a> {
    at: Point,
    /// `None`: a write the fold can't name.
    value: Option<Folded<'a>>,
    /// Rename provenance for a scalar bound to exactly one string literal
    /// (`my $m = 'process'`): the literal's content span, stamped as
    /// `Ref.folded_from` on calls folded through it (rule #9).
    source: Option<Span>,
    /// A loop's binding: each value is one iteration, not one of the
    /// values the name may hold at once.
    iterates: bool,
}

#[derive(Default)]
pub(super) struct ConstTable<'a> {
    writes: std::collections::HashMap<Binding, Vec<Write<'a>>>,
    /// Base spellings that ever held a value. A read of any other name
    /// answers `None` without resolving its key, which keeps the scope
    /// lookup off the common miss (`$self`, `$class`, …).
    written: std::collections::HashSet<String>,
    /// One iteration of a loop binding, for a read that has to see the
    /// iterations one at a time (`Builder::per_iteration`).
    pinned: Option<(Binding, String)>,
}

impl<'a> ConstTable<'a> {
    /// The write a read at `at` sees: the latest reaching it, ties to the
    /// later write.
    fn visible(&self, key: &Binding, at: ReadPoint) -> Option<&Write<'a>> {
        self.writes
            .get(key)?
            .iter()
            .filter(|w| at.reaches(w.at))
            .fold(None, |best: Option<&Write<'a>>, w| match best {
                Some(b) if b.at > w.at => Some(b),
                _ => Some(w),
            })
    }
}

/// A key written again holds the later value.
fn last_of_each_key(mut pairs: Vec<HashPair>) -> Vec<HashPair> {
    let mut seen = std::collections::HashSet::new();
    pairs.reverse();
    pairs.retain(|p| p.key.as_ref().is_none_or(|key| seen.insert(key.clone())));
    pairs.reverse();
    pairs
}

impl<'a> Builder<'a> {
    /// `name` as written at `at`, from any phase: the scope is found by
    /// position.
    fn const_key(&self, name: &str, at: Point) -> Binding {
        self.binding_key_in(name, at, self.scope_at_point(at))
    }

    /// `name` as written at `at` during the walk, where the scope in force
    /// is in hand.
    pub(super) fn binding_key_here(&self, name: &str, at: Point) -> Binding {
        // A pass after the walk has no scope stack: the name binds in the
        // scope it is written in.
        let scope = self.scope_stack.last().copied().unwrap_or_else(|| self.scope_at_point(at));
        self.binding_key_in(name, at, scope)
    }

    /// Resolve a name as written at `at` in `scope`. A sigiled unqualified
    /// name binds to the innermost declaration visible there, by the rule
    /// `resolve_variable_refs` applies post-walk; an `our` declaration, an
    /// undeclared name, a qualified name and a bareword constant are
    /// package entries.
    pub(super) fn binding_key_in(&self, name: &str, at: Point, scope: ScopeId) -> Binding {
        if let Some((pkg, base)) = split_qualified_var(name, &PERL_SPELLINGS) {
            return Binding::Package(pkg.to_string(), base);
        }
        if let (Some(pkg), base) = split_qualified(name, &PERL_SPELLINGS) {
            return Binding::Package(PERL_SPELLINGS.qualifier_package(pkg).to_string(), base.to_string());
        }
        let use_pkg = self.package_at_pos(at);
        if name.starts_with(|c| PERL_SPELLINGS.is_sigil(c)) {
            // `@_` cannot be declared; a symbol for it is a mention.
            if crate::model::conventions::is_argument_array(name) {
                return crate::model::file_analysis::unbound_variable(&self.scopes, name, use_pkg.unwrap_or("main"), scope).0;
            }
            if let Some(sym) = self.visible_variable_decl(name, at, scope, use_pkg) {
                let sym = &self.symbols[sym.0 as usize];
                return match super::fold::our_gate(sym) {
                    Some(pkg) => Binding::Package(pkg.to_string(), name.to_string()),
                    None => Binding::Lexical(sym.id),
                };
            }
            return crate::model::file_analysis::unbound_variable(&self.scopes, name, use_pkg.unwrap_or("main"), scope).0;
        }
        Binding::Package(use_pkg.unwrap_or("main").to_string(), name.to_string())
    }

    /// The declaration a use of `name` at `at` binds to, of those the walk
    /// has reached, or the one whose statement `at` opens.
    fn visible_variable_decl(&self, name: &str, at: Point, scope: ScopeId, use_pkg: Option<&str>) -> Option<SymbolId> {
        use crate::model::file_analysis::{variable_use, FieldsSeen, VariableUse};
        let chain = crate::model::file_analysis::lookup_chain(&self.scopes, scope);
        let opened = |scope| self.symbols.variable_opened_at(name, scope, at, use_pkg.unwrap_or("main"));
        if let Some(id) = chain.scopes().find_map(opened) {
            return Some(id);
        }
        match variable_use(name, at, chain, use_pkg, &PERL_SPELLINGS, &self.symbols, FieldsSeen::AsDeclared) {
            VariableUse::Declared(id) => Some(id),
            VariableUse::Global { .. } | VariableUse::GatedOur => None,
        }
    }

    /// The write `read` sees: one reaching its site, which skips the
    /// statement a modifier's condition is evaluated before.
    fn visible_constant(&self, name: &str, read: Node<'a>) -> Option<&Write<'a>> {
        if !self.consts.written.contains(&name_match_key(name, &PERL_SPELLINGS)) {
            return None;
        }
        let at = self.read_point_of(read);
        self.consts.visible(&self.const_key(name, at.at), at)
    }

    /// The constant string values `name` holds where `read` is.
    pub(super) fn resolve_constant_strings(&self, name: &str, read: Node<'a>) -> Option<Vec<String>> {
        if let Some((key, value)) = &self.consts.pinned {
            if self.consts.written.contains(&name_match_key(name, &PERL_SPELLINGS))
                && self.const_key(name, read.start_position()) == *key
            {
                return Some(vec![value.clone()]);
            }
        }
        match self.visible_constant(name, read)?.value.as_ref()? {
            Folded::Strings(values) => Some(values.clone()),
            Folded::Callable(_) | Folded::Hash(_) => None,
        }
    }

    /// The callable `name` holds where `read` is, as it was written
    /// (`my $h = sub {...}; get '/x' => $h` reads the `sub {...}`).
    pub(super) fn resolve_constant_callable(&self, name: &str, read: Node<'a>) -> Option<Node<'a>> {
        match self.visible_constant(name, read)?.value.as_ref()? {
            Folded::Callable(node) => Some(*node),
            Folded::Strings(_) | Folded::Hash(_) => None,
        }
    }

    /// The writes the hash `name` holds where `read` is.
    pub(super) fn constant_hash_writes(&self, name: &str, read: Node<'a>) -> &[HashWrite<'a>] {
        match self.visible_constant(name, read).and_then(|w| w.value.as_ref()) {
            Some(Folded::Hash(writes)) => writes,
            _ => &[],
        }
    }

    /// The pairs the hash `name` holds where `read` is; none for a hash the
    /// fold can't read.
    fn resolve_constant_hash(&self, name: &str, read: Node<'a>) -> Vec<HashPair> {
        let pairs = |write: &HashWrite<'a>| match *write {
            HashWrite::List(list) => self.hash_pairs(list),
            HashWrite::Keys(keys) => {
                self.extract_string_names(keys).into_iter().map(|k| HashPair { key: Some(k), names: vec![] }).collect()
            }
        };
        last_of_each_key(self.constant_hash_writes(name, read).iter().flat_map(pairs).collect())
    }

    /// The pairs a list makes as a hash's contents, `%other` spliced in.
    pub(super) fn hash_pairs(&self, list: Node<'a>) -> Vec<HashPair> {
        let mut pairs = Vec::new();
        let mut key: Option<Option<String>> = None;
        for element in crate::cst::list_elements_or_self(list) {
            // A word quoted by its `=>` is a key, whatever came before it.
            let value_of = if element.is(Kind::AutoquotedBareword) { None } else { key.take() };
            if let Some(key) = value_of {
                pairs.push(HashPair { key, names: self.names_in_reference(element) });
            } else if element.is(Kind::Hash) {
                pairs.extend(self.resolve_constant_hash(element.utf8_text(self.source).unwrap_or_default(), element));
            } else if element.is(Kind::AnonymousArrayExpression) {
                // No key is a list: what stands before it is unread.
                pairs.push(HashPair { key: None, names: self.names_in_reference(element) });
            } else {
                key = Some(self.literal_key(&crate::cst::Element::Node(element)).map(|(text, _)| text));
            }
        }
        last_of_each_key(pairs)
    }

    /// The names listed in the array `value` refers to: `[...]` or `\@names`.
    fn names_in_reference(&self, value: Node<'a>) -> Vec<(String, Span)> {
        match value.kind_of() {
            Kind::AnonymousArrayExpression => self.extract_string_list(value),
            Kind::RefgenExpression => {
                let array = value.elements().next().filter(|operand| operand.is(Kind::Array));
                array.map_or_else(Vec::new, |array| self.extract_string_list(array))
            }
            _ => vec![],
        }
    }

    /// The names a list element that is no literal stands for: a constant,
    /// `@names`, or a list read out of a hash of either.
    pub(super) fn fold_list_element(&self, element: Node<'a>) -> Vec<(String, Span)> {
        let span = node_to_span(element);
        if let Some(values) = element.utf8_text(self.source).ok().and_then(|t| self.resolve_constant_strings(t, element)) {
            return values.into_iter().map(|v| (v, span)).collect();
        }
        match element.kind_of() {
            // `@{ $h{key} }`
            Kind::Array => {
                let Some(held) = crate::cst::deref_operand_expr(element) else { return vec![] };
                let Some((hash, key)) = self.named_hash_element(held) else { return vec![] };
                let Some((key, _)) = self.literal_key(&crate::cst::Element::Node(key)) else { return vec![] };
                let pairs = self.resolve_constant_hash(&hash, element);
                pairs.into_iter().find(|p| p.key.as_ref() == Some(&key)).map_or_else(Vec::new, |p| p.names)
            }
            Kind::Func1opCallExpression => {
                let keys = self.pairs_viewed_by(element, ListOp::Keys).into_iter().filter_map(|p| p.key);
                keys.map(|k| (k, span)).collect()
            }
            Kind::MapGrepExpression => self.fold_map_grep(element),
            _ => vec![],
        }
    }

    /// `map { @$_ } values %h`, and `grep { exists $h{$_} } LIST` or its
    /// negation.
    fn fold_map_grep(&self, node: Node<'a>) -> Vec<(String, Span)> {
        let Some(list) = node.field(Field::List) else { return vec![] };
        let callback = node.field(Field::Callback).and_then(|cb| crate::cst::map_callback_template(cb, self.source));
        let Some(mut callback) = callback else { return vec![] };
        let is_topic = |n: Node<'a>| n.utf8_text(self.source).is_ok_and(|t| t == "$_");
        if self.builtin_call_name(node).as_deref() == Some("map") {
            let list = crate::cst::peel_groups(list);
            let flattens = callback.is(Kind::Array) && crate::cst::deref_operand_expr(callback).is_some_and(is_topic);
            if !flattens {
                return vec![];
            }
            return self.pairs_viewed_by(list, ListOp::Values).into_iter().flat_map(|p| p.names).collect();
        }
        let mut keeps = true;
        while callback.is(Kind::UnaryExpression) && matches!(self.builtin_call_name(callback).as_deref(), Some("!" | "not")) {
            let Some(operand) = callback.field(Field::Operand) else { return vec![] };
            (callback, keeps) = (crate::cst::peel_groups(operand), !keeps);
        }
        let asked = Some(callback)
            .filter(|c| c.is(Kind::Func1opCallExpression))
            .filter(|c| self.builtin_call_name(*c).as_deref().and_then(asks_of_operand) == Some(Asked::Exists))
            .and_then(crate::cst::argument_list)
            .and_then(|element| self.named_hash_element(crate::cst::peel_groups(element)));
        let Some((hash, _)) = asked.filter(|(_, key)| is_topic(*key)) else { return vec![] };
        if self.constant_hash_writes(&hash, node).is_empty() {
            return vec![];
        }
        let held: std::collections::HashSet<String> =
            self.resolve_constant_hash(&hash, node).into_iter().filter_map(|p| p.key).collect();
        self.extract_string_list(list).into_iter().filter(|(name, _)| held.contains(name) == keeps).collect()
    }

    /// The pairs of `%h` in `keys %h` or `values %h`, whichever `view` is.
    fn pairs_viewed_by(&self, call: Node<'a>, view: ListOp) -> Vec<HashPair> {
        if !call.is(Kind::Func1opCallExpression)
            || self.builtin_call_name(call).as_deref().and_then(builtin_list_op) != Some(view)
        {
            return vec![];
        }
        let hash = crate::cst::argument_list(call).map(crate::cst::peel_groups).filter(|h| h.is(Kind::Hash));
        let Some(hash) = hash else { return vec![] };
        self.resolve_constant_hash(hash.utf8_text(self.source).unwrap_or_default(), hash)
    }

    /// `$h{key}` as the hash it reads, `%h`, and its key.
    fn named_hash_element(&self, element: Node<'a>) -> Option<(String, Node<'a>)> {
        if !element.is(Kind::HashElementExpression) {
            return None;
        }
        Some((self.hash_named_by(element.field(Field::Hash)?)?, element.field(Field::Key)?))
    }

    /// The hash a container spells with its element's sigil: `%h` for the
    /// `$h` of `$h{k}` and the `@h` of `@h{LIST}`.
    pub(super) fn hash_named_by(&self, container: Node<'a>) -> Option<String> {
        if crate::cst::deref_operand(container).is_some() {
            return None;
        }
        let name = container.utf8_text(self.source).ok()?.trim_start_matches(|c| PERL_SPELLINGS.is_sigil(c));
        Some(format!("%{name}"))
    }

    /// `read` evaluated once per iteration of the innermost loop binding in
    /// force at `at`: `*{"P::$_"} = \&$_ for qw(a b)` pairs `P::a` with `a`,
    /// where folding each side over the whole list loses which goes with
    /// which. Without a loop binding, `read` runs once.
    pub(super) fn per_iteration<T>(&mut self, at: Node<'a>, mut read: impl FnMut(&Self) -> T) -> Vec<T> {
        let point = self.read_point_of(at);
        let innermost = self
            .consts
            .writes
            .iter()
            .filter_map(|(key, _)| Some((key, self.consts.visible(key, point)?)))
            .filter_map(|(key, w)| match &w.value {
                Some(Folded::Strings(values)) if w.iterates => Some((key, w.at, values)),
                _ => None,
            })
            .max_by_key(|(_, at, _)| *at)
            .map(|(key, _, values)| (key.clone(), values.clone()));
        let Some((key, values)) = innermost else { return vec![read(self)] };
        let out = values
            .into_iter()
            .map(|v| {
                self.consts.pinned = Some((key.clone(), v));
                read(self)
            })
            .collect();
        self.consts.pinned = None;
        out
    }

    /// The callable `value` passes, as written: `sub {...}` or `\&name`
    /// itself, or the one a scalar holds by constant fold.
    pub(super) fn passed_callable(&self, value: Node<'a>) -> Option<Node<'a>> {
        if crate::cst::is_written_callable(value) {
            return Some(value);
        }
        if value.is(Kind::Scalar) {
            return self.resolve_constant_callable(value.utf8_text(self.source).ok()?, value);
        }
        None
    }

    /// The source literal of a single-literal fold of `name` where `read` is.
    pub(super) fn constant_string_source(&self, name: &str, read: Node<'a>) -> Option<Span> {
        self.visible_constant(name, read)?.source
    }

    /// The one write: after `write` (the node the write belongs to), `name`
    /// folds to `values`. `None` (or an empty list) is a write the fold
    /// can't name, which clears it.
    pub(super) fn write_constant(&mut self, name: &str, write: Node<'_>, values: Option<Vec<String>>) {
        self.push_constant(name, write.end_position(), values.map(Folded::Strings), None, false);
    }

    /// After `write`, `name` holds `callable` (an anonymous sub or `\&name`).
    pub(super) fn write_constant_callable(&mut self, name: &str, write: Node<'_>, callable: Node<'a>) {
        self.push_constant(name, write.end_position(), Some(Folded::Callable(callable)), None, false);
    }

    /// After `write`, the hash `name` holds what `writes` made of it.
    pub(super) fn write_constant_hash(&mut self, name: &str, write: Node<'_>, writes: Vec<HashWrite<'a>>) {
        self.push_constant(name, write.end_position(), Some(Folded::Hash(writes)), None, false);
    }

    /// A loop's binding of `name`, one value per iteration, from `at` (where
    /// its body starts).
    pub(super) fn write_iteration(&mut self, name: &str, at: Point, values: Vec<String>) {
        self.push_constant(name, at, Some(Folded::Strings(values)), None, true);
    }

    /// `write_constant` for a scalar bound to exactly one string literal,
    /// keeping the literal's span for rename.
    pub(super) fn write_constant_literal(&mut self, name: &str, write: Node<'_>, value: String, source: Span) {
        self.push_constant(name, write.end_position(), Some(Folded::Strings(vec![value])), Some(source), false);
    }

    /// Bind the topic `$_` to `values` for the extent of `node`; the outer
    /// topic resumes at its end.
    pub(super) fn with_topic(&mut self, node: Node<'a>, values: Vec<String>) {
        let outer = self.resolve_constant_strings("$_", node);
        self.push_constant("$_", node.start_position(), Some(Folded::Strings(values)), None, true);
        self.push_constant("$_", node.end_position(), outer.map(Folded::Strings), None, false);
    }

    fn push_constant(&mut self, name: &str, at: Point, value: Option<Folded<'a>>, source: Option<Span>, iterates: bool) {
        let value = value.filter(|v| !matches!(v, Folded::Strings(s) if s.is_empty()));
        let spelling = name_match_key(name, &PERL_SPELLINGS);
        if value.is_some() {
            self.consts.written.insert(spelling);
        } else if !self.consts.written.contains(&spelling) {
            // Clearing a name that never held a value changes no read.
            return;
        }
        let key = self.const_key(name, at);
        self.consts.writes.entry(key).or_default().push(Write { at, value, source, iterates });
    }
}
