FROM python:3.12-slim

WORKDIR /workspace

RUN pip install --no-cache-dir numpy pydantic PyYAML \
    && pip install --no-cache-dir https://github.com/zuhalsicim/invaria/releases/download/v1.3.0/invaria-1.3.0-py3-none-any.whl

COPY workspace/ /workspace/
