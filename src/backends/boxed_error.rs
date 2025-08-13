use std::error::Error;
use std::fmt::{self, Display, Debug};

pub struct BoxedError(pub Box<dyn Error + Send + Sync + 'static>);

impl Debug for BoxedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Debug::fmt(&self.0, f)
    }
}

impl Display for BoxedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.0, f)
    }
}

impl Error for BoxedError {}
