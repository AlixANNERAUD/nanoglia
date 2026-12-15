//! The line the user types in a terminal, one byte at a time, and the commands among the lines.
//!
//! A terminal in raw mode sends each key as it is pressed and shows only what the firmware sends
//! back: [`LineEditor::push`] says what to send back for each byte.

/// The longest line, in bytes.
pub const LINE: usize = 256;

/// What the firmware sends back for a byte, and what it does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edit {
    /// Nothing to send.
    Nothing,
    /// The byte was added to the line: send it back.
    Echo(u8),
    /// The last character was removed: send `"\x08 \x08"` (back, space, back).
    Erase,
    /// The line is full and the character is dropped: tell the user.
    Full,
    /// The user pressed Enter: [`LineEditor::take`] gives the line.
    Enter,
}

/// Where the editor is in an escape sequence: the bytes of a key such as an arrow
/// (`ESC [ A`), which a terminal sends instead of a character. A byte that cannot continue the
/// sequence (a control character such as a carriage return, or a byte from 0x80 up) ends it and
/// is processed as if no sequence had started.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Escape {
    None,
    /// After `ESC`: `[`, `O`, another `ESC`, or one printable character (Alt with a key).
    Start,
    /// After `ESC [`: parameter and intermediate bytes, up to a final byte from `@` to `~`.
    Control,
    /// After `ESC O`: one printable character.
    Single,
}

/// A line of at most [`LINE`] bytes, edited with Backspace.
///
/// - A carriage return, a line feed, or a carriage return and a line feed end the line.
/// - Backspace or Delete removes the last character, all the bytes of a UTF-8 character.
/// - An escape sequence and the other control characters are dropped.
/// - When a character does not fit, it is dropped whole, with the rest of the line, and
///   [`LineEditor::take`] says that the line was cut.
#[derive(Clone, Debug)]
pub struct LineEditor {
    line: [u8; LINE],
    length: usize,
    /// The last byte was a carriage return.
    after_return: bool,
    escape: Escape,
    /// Characters were dropped since the start of the line.
    cut: bool,
    /// The continuation bytes of a dropped character follow.
    dropping: bool,
}

impl Default for LineEditor {
    fn default() -> Self {
        Self::new()
    }
}

impl LineEditor {
    /// An empty line.
    pub const fn new() -> Self {
        Self {
            line: [0; LINE],
            length: 0,
            after_return: false,
            escape: Escape::None,
            cut: false,
            dropping: false,
        }
    }

    /// Adds `byte` to the line.
    pub fn push(&mut self, byte: u8) -> Edit {
        let after_return = core::mem::replace(&mut self.after_return, byte == b'\r');
        let printable = (0x20..0x7F).contains(&byte);
        let (escape, dropped) = match (self.escape, byte) {
            (Escape::None, _) => (Escape::None, false),
            (Escape::Start, 0x1B) => (Escape::Start, true),
            (Escape::Start, b'[') => (Escape::Control, true),
            (Escape::Start, b'O') => (Escape::Single, true),
            (Escape::Control, 0x20..0x40) => (Escape::Control, true),
            (Escape::Start | Escape::Control | Escape::Single, _) => (Escape::None, printable),
        };
        self.escape = escape;
        if dropped {
            return Edit::Nothing;
        }
        if self.dropping && byte & 0xC0 == 0x80 {
            return Edit::Nothing;
        }
        self.dropping = false;
        match byte {
            b'\n' if after_return => Edit::Nothing,
            b'\r' | b'\n' => Edit::Enter,
            0x08 | 0x7F => {
                if self.length == 0 {
                    return Edit::Nothing;
                }
                while self.length > 0 {
                    self.length -= 1;
                    if self.line[self.length] & 0xC0 != 0x80 {
                        break;
                    }
                }
                Edit::Erase
            }
            0x1B => {
                self.escape = Escape::Start;
                Edit::Nothing
            }
            byte if byte < 0x20 => Edit::Nothing,
            byte => {
                // The bytes of the character this byte starts; 1 for a continuation byte.
                let size = match byte.leading_ones() {
                    2..=4 => byte.leading_ones() as usize,
                    _ => 1,
                };
                if self.cut || self.length + size > LINE {
                    self.cut = true;
                    self.dropping = size > 1;
                    return Edit::Full;
                }
                self.line[self.length] = byte;
                self.length += 1;
                Edit::Echo(byte)
            }
        }
    }

    /// The line, and whether characters were dropped because it was full. Starts a new line.
    pub fn take(&mut self) -> (&[u8], bool) {
        let length = core::mem::take(&mut self.length);
        let cut = core::mem::take(&mut self.cut);
        self.dropping = false;
        (&self.line[..length], cut)
    }
}

/// A line that starts with `/`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    /// `/limit N`: generate at most `N` tokens; `None` for `N` 0, until the end of the text or of
    /// the caches.
    Limit(Option<usize>),
    /// `/help`, or any other line that starts with `/`: the list of commands.
    Help,
}

/// The command of `line`, or `None` if it does not start with `/`.
pub fn command(line: &[u8]) -> Option<Command> {
    let words = line.strip_prefix(b"/")?.trim_ascii();
    let number = words
        .strip_prefix(b"limit")
        .filter(|number| number.first().is_some_and(u8::is_ascii_whitespace))
        .and_then(|number| core::str::from_utf8(number.trim_ascii()).ok())
        .and_then(|number| number.parse::<usize>().ok());
    Some(match number {
        Some(0) => Command::Limit(None),
        Some(number) => Command::Limit(Some(number)),
        None => Command::Help,
    })
}
