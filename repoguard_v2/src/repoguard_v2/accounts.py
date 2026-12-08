"""Optional Cognito hosted login using discovery, PKCE, state and ID-token validation."""

import os
from urllib.parse import quote, urlencode

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse
from starlette.middleware.sessions import SessionMiddleware


def configure_accounts(app: FastAPI):
    from authlib.integrations.base_client import OAuthError
    from authlib.integrations.starlette_client import OAuth

    issuer = os.environ["RG_COGNITO_ISSUER"].rstrip("/")
    public = os.environ["RG_PUBLIC_URL"].rstrip("/")
    if not public.startswith("https://") or not issuer.startswith("https://"):
        raise ValueError("Cognito mode requires HTTPS URLs.")
    app.add_middleware(
        SessionMiddleware,
        secret_key=os.environ["RG_SESSION_SECRET"],
        https_only=True,
        same_site="lax",
        max_age=3600,
    )
    oauth = OAuth()
    client = oauth.register(
        name="cognito",
        client_id=os.environ["RG_COGNITO_CLIENT_ID"],
        client_secret=os.getenv("RG_COGNITO_CLIENT_SECRET"),
        server_metadata_url=issuer + "/.well-known/openid-configuration",
        client_kwargs={"scope": "openid email", "code_challenge_method": "S256"},
    )

    @app.get("/auth/login")
    async def login(request: Request):
        return await client.authorize_redirect(request, public + "/auth/callback")

    @app.get("/auth/callback")
    async def callback(request: Request):
        try:
            token = await client.authorize_access_token(request)
            claims = token["userinfo"]
            if claims.get("iss") != issuer or not claims.get("sub"):
                raise HTTPException(401, "Invalid sign-in.")
        except (OAuthError, KeyError) as exc:
            raise HTTPException(401, "Sign-in failed.") from exc
        request.session.clear()
        request.session["sub"] = claims["sub"]
        return RedirectResponse("/app/")

    @app.post("/auth/logout")
    async def logout(request: Request):
        if request.headers.get("x-repoguard") != "workspace":
            raise HTTPException(403)
        request.session.clear()
        return {"signed_out": True}
