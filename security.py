"""Single-operator bearer authentication; public benchmark remains read-only."""
import hmac
import os

from fastapi import HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

bearer = HTTPBearer(auto_error=False)


def configured_token():
    return os.environ.get("MODELFORGE_API_TOKEN", "")


def require_operator(credentials: HTTPAuthorizationCredentials | None = Security(bearer)):
    token = configured_token()
    if not token:
        if os.environ.get("MODELFORGE_REQUIRE_AUTH") == "1":
            raise HTTPException(503, "Operator authentication is not configured")
        return
    candidate = credentials.credentials if credentials else ""
    if not hmac.compare_digest(candidate.encode(), token.encode()):
        raise HTTPException(401, "Enter the workbench access token", headers={"WWW-Authenticate": "Bearer"})
