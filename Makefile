# Convenience wrapper for the NVIDIA backend plugin build.
.PHONY: all clean

all:
	bash build.sh

clean:
	rm -rf build
	rm -f kestrel_backend_nvidia_v1.dll
