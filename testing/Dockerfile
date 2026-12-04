# Open WebUI with the official claude CLI, for the "Claude (subscription)" Pipe.
ARG OPENWEBUI_TAG=main
FROM ghcr.io/open-webui/open-webui:${OPENWEBUI_TAG}

# "stable", "latest" or an exact version such as 2.1.316 (>= 2.1.280 required).
ARG CLAUDE_VERSION=stable

# Native installer -> copy the single binary to a path every user can run, then
# drop the installer's per-user leftovers.
RUN curl -fsSL https://claude.ai/install.sh | bash -s "${CLAUDE_VERSION}" \
 && install -m 0755 "$(readlink -f "$HOME/.local/bin/claude")" /usr/local/bin/claude \
 && rm -rf "$HOME/.local/bin/claude" "$HOME/.local/share/claude" "$HOME/.claude" "$HOME/.claude.json" \
 && claude --version

# The image is pinned; never self-update at runtime.
ENV DISABLE_AUTOUPDATER=1
