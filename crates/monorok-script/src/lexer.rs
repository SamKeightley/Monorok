//! Luau-subset lexer producing line-stamped tokens for gameplay scripts (`SCR-001`, `SCR-006`).

#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind {
    Ident(String),
    Number(f64),
    KwLocal,
    KwFunction,
    KwEnd,
    KwIf,
    KwThen,
    KwElseIf,
    KwElse,
    KwWhile,
    KwFor,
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
    Comma,
    Colon,
    Dot,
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

/// Tokenizes Luau gameplay source into line-numbered tokens.
///
/// # Errors
/// Returns `(line, message)` if an invalid number or unrecognized symbol is encountered.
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
        // `--` single-line comment.
        if ch == '-' && chars.get(i + 1) == Some(&'-') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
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
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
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
            ('=', _) => (TokenKind::Assign, 1),
            ('<', _) => (TokenKind::Lt, 1),
            ('>', _) => (TokenKind::Gt, 1),
            ('(', _) => (TokenKind::LParen, 1),
            (')', _) => (TokenKind::RParen, 1),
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
