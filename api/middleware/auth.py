from datetime import datetime, timedelta
from uuid import uuid4
from fastapi import Request, Response
from jose import jwt, JWTError
from config.settings import settings
from utils.logger import get_logger

log = get_logger("Auth")


def create_token(session_id: str) -> str:
    expire = datetime.utcnow() + timedelta(days=settings.jwt_expires_in_days)
    return jwt.encode(
        {"session_id": session_id, "exp": expire},
        settings.jwt_secret,
        algorithm="HS256",
    )


def read_session_id(request: Request) -> str | None:
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer ") and auth[7:]:
        try:
            payload = jwt.decode(auth[7:], settings.jwt_secret, algorithms=["HS256"])
            session_id = payload.get("session_id")
            if isinstance(session_id, str) and session_id:
                log.debug(f"Authenticated: {session_id}")
                return session_id
        except JWTError:
            log.warning("Invalid session token")
    return None


def get_or_create_session(request: Request, response: Response) -> str:
    session_id = read_session_id(request)
    if session_id is not None:
        return session_id

    # Anonymous fallback
    session_id = str(uuid4())
    new_token = create_token(session_id)
    response.headers["X-Session-Token"] = new_token
    log.info(f"Anonymous session: {session_id}")
    return session_id
