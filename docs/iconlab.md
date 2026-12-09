# ICON Lab setup for FUNNEL

## Environment

- The server runs Ubuntu 22.04 LTS and provides Conda and build tools. Initialize the supplied Conda during first-time account setup and check with the lab administrator before installing additional server software.
- The guide leaves the Python version and job scheduler unspecified.
- Rishabh launches all FUNNEL jobs on lab hardware.

## Storage

- Keep your home directory at or below 200 GB. Store large datasets on the lab NAS and use your assigned NAS directory for large project files such as checkpoints and raw rollouts. Check usage with `ncdu`. A `~/nas` symlink to your NAS overflow folder makes this easy.

## GPU sharing and etiquette

- Check GPU usage with `nvtop` and set `CUDA_VISIBLE_DEVICES` to the free devices your run needs before importing GPU libraries. Give advance notice in the lab's server channel when you expect to use multiple GPUs.
- Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` for workloads that use XLA.
- Close idle terminal sessions and clean up unused containers and images. Ask the lab administrator before using Docker.
- Give the lab at least 24 hours' notice before changing shared dependencies, server settings, or hardware.
