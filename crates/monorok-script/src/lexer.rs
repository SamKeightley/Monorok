//! Luau gameplay lexer producing line-stamped tokens including strings, tables, indexing,
//! length `#`, concatenation `..`, and generic `for .. in` loops (`SCR-001`, `SCR-006`).

#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind {
    Ident(String),
    Number(f64),
    Str(String),
    KwLocal,
    KwFunction,
    KwEnd,
    KwIf,
    KwThen,
    KwElseIf,
    KwElse,
    KwWhile,
    KwFor,
    KwIn,
    KwBreak,
    KwNil,
    KwDo,
    KwReturn,
    KwAnd,
    KwOr,
    KwNot,
    KwTrue,
    KwFalse,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Colon,
    Dot,
    Concat,
    Hash,
    Assign,
    Eq,
    NotEq,
    Lt,
    Le,
    Gt,
    Ge,
    Plus,
    Minus,
    Star,
    Slash,
    Eof,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub line: u32,
}

fn keyword_or_ident(word: &str) -> TokenKind {
    match word {
        "local" => TokenKind::KwLocal,
        "function" => TokenKind::KwFunction,
        "end" => TokenKind::KwEnd,
        "if" => TokenKind::KwIf,
        "then" => TokenKind::KwThen,
        "elseif" => TokenKind::KwElseIf,
        "else" => TokenKind::KwElse,
        "while" => TokenKind::KwWhile,
        "for" => TokenKind::KwFor,
        "in" => TokenKind::KwIn,
        "break" => TokenKind::KwBreak,
        "nil" => TokenKind::KwNil,
        "do" => TokenKind::KwDo,
        "return" => TokenKind::KwReturn,
        "and" => TokenKind::KwAnd,
        "or" => TokenKind::KwOr,
        "not" => TokenKind::KwNot,
        "true" => TokenKind::KwTrue,
        "false" => TokenKind::KwFalse,
        _ => TokenKind::Ident(word.to_string()),
    }
}

fn lex_string(chars: &[char], start: usize, line: u32) -> Result<(String, usize), (u32, String)> {
    let quote = chars[start];
    let mut idx = start + 1;
    let mut out = String::new();
    while idx < chars.len() {
        let c = chars[idx];
        if c == '\n' {
            return Err((line, "unterminated string literal".to_string()));
        }
        if c == quote {
            return Ok((out, idx + 1));
        }
        if c == '\\' {
            let Some(&esc) = chars.get(idx + 1) else {
                return Err((line, "unterminated escape sequence".to_string()));
            };
            out.push(match esc {
                'n' => '\n',
                't' => '\t',
                'r' => '\r',
                other => other,
            });
            idx += 2;
        } else {
            out.push(c);
            idx += 1;
        }
    }
    Err((line, "unterminated string literal at EOF".to_string()))
}

/// Tokenizes Luau gameplay source into line-numbered tokens.
///
/// # Errors
/// Returns `(line, message)` if an invalid number, unterminated string, or unrecognized symbol occurs.
pub fn tokenize_luau(src: &str) -> Result<Vec<Token>, (u32, String)> {
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0usize;
    let mut line = 1u32;
    let mut tokens = Vec::new();

    while i < chars.len() {
        let ch = chars[i];
        if ch == '\n' {
            line += 1;
            i += 1;
            continue;
        }
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if ch == '-' && chars.get(i + 1) == Some(&'-') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if ch == '"' || ch == '\'' {
            let (s, next_i) = lex_string(&chars, i, line)?;
            tokens.push(Token {
                kind: TokenKind::Str(s),
                line,
            });
            i = next_i;
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            tokens.push(Token {
                kind: keyword_or_ident(&word),
                line,
            });
            continue;
        }
        if ch.is_ascii_digit() {
            let start = i;
            while i < chars.len()
                && (chars[i].is_ascii_digit()
                    || (chars[i] == '.' && chars.get(i + 1) != Some(&'.')))
            {
                i += 1;
            }
            let raw: String = chars[start..i].iter().collect();
            let val = raw
                .parse::<f64>()
                .map_err(|_| (line, format!("invalid numeric literal '{raw}'")))?;
            tokens.push(Token {
                kind: TokenKind::Number(val),
                line,
            });
            continue;
        }

        let two = chars.get(i + 1).copied();
        let (kind, step) = match (ch, two) {
            ('=', Some('=')) => (TokenKind::Eq, 2),
            ('~', Some('=')) => (TokenKind::NotEq, 2),
            ('<', Some('=')) => (TokenKind::Le, 2),
            ('>', Some('=')) => (TokenKind::Ge, 2),
            ('.', Some('.')) => (TokenKind::Concat, 2),
            ('=', _) => (TokenKind::Assign, 1),
            ('<', _) => (TokenKind::Lt, 1),
            ('>', _) => (TokenKind::Gt, 1),
            ('(', _) => (TokenKind::LParen, 1),
            (')', _) => (TokenKind::RParen, 1),
            ('{', _) => (TokenKind::LBrace, 1),
            ('}', _) => (TokenKind::RBrace, 1),
            ('[', _) => (TokenKind::LBracket, 1),
            (']', _) => (TokenKind::RBracket, 1),
            ('#', _) => (TokenKind::Hash, 1),
            (',', _) => (TokenKind::Comma, 1),
            (':', _) => (TokenKind::Colon, 1),
            ('.', _) => (TokenKind::Dot, 1),
            ('+', _) => (TokenKind::Plus, 1),
            ('-', _) => (TokenKind::Minus, 1),
            ('*', _) => (TokenKind::Star, 1),
            ('/', _) => (TokenKind::Slash, 1),
            _ => return Err((line, format!("unexpected character '{ch}' in Luau script"))),
        };
        tokens.push(Token { kind, line });
        i += step;
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        line,
    });
    Ok(tokens)
}
