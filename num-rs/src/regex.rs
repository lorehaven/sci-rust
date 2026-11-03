//! A small backtracking regular-expression engine with Python's `re` syntax for the common cases: literals, `.`, classes
//! (`[a-z]`, `[^0-9]`, `\d \w \s` and their negations), groups (`(...)`, `(?:...)`), alternation, the quantifiers
//! `* + ? {m} {m,} {m,n}` (greedy, or lazy with a trailing `?`), the anchors `^ $` and the word boundary `\b`. It is
//! what `fromregex` needs.

use crate::error::{NumError, Result};

#[derive(Clone, Debug)]
enum ClassItem {
    Range(char, char),
    Digit(bool),
    Word(bool),
    Space(bool),
}

#[derive(Clone, Debug)]
enum Node {
    Char(char),
    Any,
    Class {
        negate: bool,
        items: Vec<ClassItem>,
    },
    Start,
    End,
    WordBoundary(bool),
    Group(Box<Node>, Option<usize>),
    Alt(Vec<Node>),
    Concat(Vec<Node>),
    Repeat {
        node: Box<Node>,
        min: usize,
        max: usize,
        greedy: bool,
    },
}

/// A compiled pattern.
#[derive(Clone, Debug)]
pub struct Regex {
    root: Node,
    groups: usize,
}

struct Parser {
    chars: Vec<char>,
    pos: usize,
    groups: usize,
}

fn bad(what: &str) -> NumError {
    NumError::new(
        crate::error::ErrorKind::Pattern,
        format!("invalid regular expression: {what}"),
    )
}

impl Parser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn alternation(&mut self) -> Result<Node> {
        let mut branches = vec![self.concat()?];
        while self.eat('|') {
            branches.push(self.concat()?);
        }
        Ok(if branches.len() == 1 {
            branches.remove(0)
        } else {
            Node::Alt(branches)
        })
    }

    fn concat(&mut self) -> Result<Node> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let atom = self.atom()?;
            items.push(self.quantified(atom)?);
        }
        Ok(Node::Concat(items))
    }

    fn quantified(&mut self, atom: Node) -> Result<Node> {
        let (min, max) = match self.peek() {
            Some('*') => (0, usize::MAX),
            Some('+') => (1, usize::MAX),
            Some('?') => (0, 1),
            Some('{') => {
                let save = self.pos;
                self.pos += 1;
                let mut text = String::new();
                while let Some(c) = self.peek() {
                    self.pos += 1;
                    if c == '}' {
                        break;
                    }
                    text.push(c);
                }
                let parsed = match text.split_once(',') {
                    None => text.parse::<usize>().ok().map(|n| (n, n)),
                    Some((a, b)) => {
                        let lo = if a.is_empty() {
                            Some(0)
                        } else {
                            a.parse::<usize>().ok()
                        };
                        let hi = if b.is_empty() {
                            Some(usize::MAX)
                        } else {
                            b.parse::<usize>().ok()
                        };
                        lo.zip(hi)
                    }
                };
                match parsed {
                    Some(r) => {
                        let greedy = !self.eat('?');
                        return Ok(Node::Repeat {
                            node: Box::new(atom),
                            min: r.0,
                            max: r.1,
                            greedy,
                        });
                    }
                    None => {
                        self.pos = save;
                        return Ok(atom);
                    }
                }
            }
            _ => return Ok(atom),
        };
        self.pos += 1;
        let greedy = !self.eat('?');
        Ok(Node::Repeat {
            node: Box::new(atom),
            min,
            max,
            greedy,
        })
    }

    fn escape_class(c: char) -> Option<ClassItem> {
        Some(match c {
            'd' => ClassItem::Digit(true),
            'D' => ClassItem::Digit(false),
            'w' => ClassItem::Word(true),
            'W' => ClassItem::Word(false),
            's' => ClassItem::Space(true),
            'S' => ClassItem::Space(false),
            _ => return None,
        })
    }

    fn escaped_char(c: char) -> char {
        match c {
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            'f' => '\u{c}',
            'v' => '\u{b}',
            other => other,
        }
    }

    fn atom(&mut self) -> Result<Node> {
        let c = self.peek().ok_or_else(|| bad("unexpected end"))?;
        self.pos += 1;
        Ok(match c {
            '.' => Node::Any,
            '^' => Node::Start,
            '$' => Node::End,
            '(' => {
                let capture = if self.peek() == Some('?') {
                    self.pos += 1;
                    if !self.eat(':') {
                        return Err(bad("unsupported group syntax"));
                    }
                    None
                } else {
                    self.groups += 1;
                    Some(self.groups)
                };
                let inner = self.alternation()?;
                if !self.eat(')') {
                    return Err(bad("missing )"));
                }
                Node::Group(Box::new(inner), capture)
            }
            '[' => {
                let negate = self.eat('^');
                let mut items = Vec::new();
                let mut first = true;
                loop {
                    let c = self.peek().ok_or_else(|| bad("missing ]"))?;
                    self.pos += 1;
                    if c == ']' && !first {
                        break;
                    }
                    first = false;
                    let lo = if c == '\\' {
                        let e = self.peek().ok_or_else(|| bad("bad escape"))?;
                        self.pos += 1;
                        if let Some(item) = Self::escape_class(e) {
                            items.push(item);
                            continue;
                        }
                        Self::escaped_char(e)
                    } else {
                        c
                    };
                    if self.peek() == Some('-')
                        && self.chars.get(self.pos + 1).is_some_and(|&n| n != ']')
                    {
                        self.pos += 1;
                        let mut hi = self.peek().ok_or_else(|| bad("bad range"))?;
                        self.pos += 1;
                        if hi == '\\' {
                            hi = Self::escaped_char(self.peek().ok_or_else(|| bad("bad escape"))?);
                            self.pos += 1;
                        }
                        items.push(ClassItem::Range(lo, hi));
                    } else {
                        items.push(ClassItem::Range(lo, lo));
                    }
                }
                Node::Class { negate, items }
            }
            '\\' => {
                let e = self.peek().ok_or_else(|| bad("bad escape"))?;
                self.pos += 1;
                if let Some(item) = Self::escape_class(e) {
                    Node::Class {
                        negate: false,
                        items: vec![item],
                    }
                } else if e == 'b' {
                    Node::WordBoundary(true)
                } else if e == 'B' {
                    Node::WordBoundary(false)
                } else {
                    Node::Char(Self::escaped_char(e))
                }
            }
            '*' | '+' | '?' => return Err(bad("nothing to repeat")),
            other => Node::Char(other),
        })
    }
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn class_matches(negate: bool, items: &[ClassItem], c: char) -> bool {
    let hit = items.iter().any(|item| match *item {
        ClassItem::Range(lo, hi) => (lo..=hi).contains(&c),
        ClassItem::Digit(yes) => c.is_ascii_digit() == yes,
        ClassItem::Word(yes) => is_word(c) == yes,
        ClassItem::Space(yes) => c.is_whitespace() == yes,
    });
    hit != negate
}

type Caps = Vec<Option<(usize, usize)>>;

fn run(
    node: &Node,
    text: &[char],
    pos: usize,
    caps: &mut Caps,
    k: &mut dyn FnMut(usize, &mut Caps) -> bool,
) -> bool {
    match node {
        Node::Char(c) => text.get(pos) == Some(c) && k(pos + 1, caps),
        Node::Any => text.get(pos).is_some_and(|&c| c != '\n') && k(pos + 1, caps),
        Node::Class { negate, items } => {
            text.get(pos)
                .is_some_and(|&c| class_matches(*negate, items, c))
                && k(pos + 1, caps)
        }
        Node::Start => pos == 0 && k(pos, caps),
        Node::End => {
            (pos == text.len() || (pos + 1 == text.len() && text[pos] == '\n')) && k(pos, caps)
        }
        Node::WordBoundary(want) => {
            let before = pos > 0 && is_word(text[pos - 1]);
            let after = pos < text.len() && is_word(text[pos]);
            ((before != after) == *want) && k(pos, caps)
        }
        Node::Group(inner, capture) => {
            let start = pos;
            let idx = *capture;
            run(inner, text, pos, caps, &mut |end, caps| {
                let old = idx.map(|i| caps[i]);
                if let Some(i) = idx {
                    caps[i] = Some((start, end));
                }
                if k(end, caps) {
                    return true;
                }
                if let (Some(i), Some(o)) = (idx, old) {
                    caps[i] = o;
                }
                false
            })
        }
        Node::Alt(branches) => branches.iter().any(|b| run(b, text, pos, caps, k)),
        Node::Concat(items) => run_seq(items, text, pos, caps, k),
        Node::Repeat {
            node,
            min,
            max,
            greedy,
        } => repeat(node, *min, *max, *greedy, text, pos, caps, 0, k),
    }
}

fn run_seq(
    items: &[Node],
    text: &[char],
    pos: usize,
    caps: &mut Caps,
    k: &mut dyn FnMut(usize, &mut Caps) -> bool,
) -> bool {
    match items.split_first() {
        None => k(pos, caps),
        Some((first, rest)) => run(first, text, pos, caps, &mut |p, caps| {
            run_seq(rest, text, p, caps, k)
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn repeat(
    node: &Node,
    min: usize,
    max: usize,
    greedy: bool,
    text: &[char],
    pos: usize,
    caps: &mut Caps,
    count: usize,
    k: &mut dyn FnMut(usize, &mut Caps) -> bool,
) -> bool {
    let more = |caps: &mut Caps, k: &mut dyn FnMut(usize, &mut Caps) -> bool| -> bool {
        count < max
            && run(node, text, pos, caps, &mut |p, caps| {
                // an empty iteration cannot make progress
                if p == pos && count >= min {
                    return false;
                }
                repeat(node, min, max, greedy, text, p, caps, count + 1, k)
            })
    };
    if count < min {
        return more(caps, k);
    }
    // the order matters: the first alternative that matches fixes the captures
    #[allow(clippy::if_same_then_else)]
    if greedy {
        more(caps, k) || k(pos, caps)
    } else {
        k(pos, caps) || more(caps, k)
    }
}

/// One match: the text of the whole match and of each group (None if the group did not take part).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Match {
    /// The whole match.
    pub whole: String,
    /// Groups 1, 2, ...
    pub groups: Vec<Option<String>>,
}

impl Regex {
    /// Compiles a pattern.
    ///
    /// # Errors
    /// `ValueError` for syntax this engine does not know.
    pub fn new(pattern: &str) -> Result<Self> {
        let mut p = Parser {
            chars: pattern.chars().collect(),
            pos: 0,
            groups: 0,
        };
        let root = p.alternation()?;
        if p.pos != p.chars.len() {
            return Err(bad("unbalanced parenthesis"));
        }
        Ok(Self {
            root,
            groups: p.groups,
        })
    }

    /// The number of capturing groups.
    #[must_use]
    pub const fn groups(&self) -> usize {
        self.groups
    }

    /// All the non-overlapping matches (`re.finditer`).
    #[must_use]
    pub fn find_all(&self, text: &str) -> Vec<Match> {
        let chars: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        let mut at = 0;
        while at <= chars.len() {
            let mut caps: Caps = vec![None; self.groups + 1];
            let mut end = None;
            if run(&self.root, &chars, at, &mut caps, &mut |e, c| {
                c[0] = Some((at, e));
                end = Some(e);
                true
            }) {
                let e = end.unwrap_or(at);
                let take = |span: Option<(usize, usize)>| {
                    span.map(|(a, b)| chars[a..b].iter().collect::<String>())
                };
                out.push(Match {
                    whole: chars[at..e].iter().collect(),
                    groups: caps[1..].iter().map(|c| take(*c)).collect(),
                });
                at = if e == at { at + 1 } else { e };
            } else {
                at += 1;
            }
        }
        out
    }
}
