# Changelog
- **[85]** (2026-04-07 10:07) Set OpenRouter backend as default with qwen/qwen3.6-plus:free model
- **[84]** (2026-04-07 03:38) Set default OpenRouter model to qwen/qwen3.6-plus:free

- Added 'qwen' alias pointing to 'qwen/qwen3.6-plus:free' in fallback aliases
- Added 'qwen' to preferred aliases list in OpenRouterModelRegistry
- Changed default model logic in Ryu init to use 'qwen' for OpenRouter backend
- **[83]** (2026-04-05 05:03) Set default model to us.anthropic.claude-opus-4-6-v1 for bedrock backend
