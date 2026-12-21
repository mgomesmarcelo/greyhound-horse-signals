"""Login dos dashboards Streamlit (streamlit-authenticator).

As credenciais e o cookie ficam em config/auth.yaml, que não vai para o git.
"""
import streamlit as st
import streamlit_authenticator as stauth
import yaml

from src.core.config import PROJECT_ROOT

AUTH_CONFIG_PATH = PROJECT_ROOT / "config" / "auth.yaml"


def require_login(cookie_suffix: str = "") -> None:
    """Mostra o formulário de login e interrompe o script (st.stop) enquanto o usuário não entrar.

    Com o usuário autenticado, põe o botão "Sair" na barra lateral. `cookie_suffix` separa o
    cookie de um dashboard do dos outros (o dashboard do cliente usa "_cliente").
    """
    with open(AUTH_CONFIG_PATH, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    authenticator = stauth.Authenticate(
        config["credentials"],
        config["cookie"]["name"] + cookie_suffix,
        config["cookie"]["key"],
        config["cookie"]["expiry_days"],
    )
    authenticator.login()

    status = st.session_state.get("authentication_status")
    if status is False:
        st.error("Utilizador ou senha incorretos.")
        st.stop()
    elif status is None:
        st.warning("Por favor, introduza as suas credenciais.")
        st.stop()

    with st.sidebar:
        authenticator.logout("Sair", "sidebar")
