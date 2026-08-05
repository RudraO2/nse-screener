try:
    from .mapping import main
except ImportError:  # pragma: no cover - direct script execution fallback
    from mapping import main


if __name__ == "__main__":
    main()
