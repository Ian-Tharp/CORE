"""CORE backend application package initializer."""

from dotenv import find_dotenv, load_dotenv

# Load .env from the current or a parent directory before any module of the app
# reads a setting: app.auth, for example, reads its keys when it is imported.
# override=True so the machine's gitignored backend/.env wins over empty values
# that docker-compose injects via ${OPENAI_API_KEY}-style interpolation (which
# otherwise shadow the real keys). Without a .env file this does nothing.
load_dotenv(find_dotenv(usecwd=True), override=True)
