from .dyformer import DyFormer


def create_model(args):
    return DyFormer(args)


__all__ = ["DyFormer", "create_model"]
