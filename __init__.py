async def comfy_entrypoint():
    """Load the ComfyUI-only module lazily so utility modules remain testable standalone."""
    try:
        from .poyo_nodes.nodes import comfy_entrypoint as entrypoint
    except ImportError:
        from poyo_nodes.nodes import comfy_entrypoint as entrypoint
    return await entrypoint()


__all__ = ["comfy_entrypoint"]
