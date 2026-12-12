FROM python:3.11-slim

WORKDIR /app

# 纯标准库实现，无第三方依赖；只拷贝应用代码与入口。
COPY app/ ./app/
COPY run.py ./run.py

ENV PYTHONUNBUFFERED=1 \
    PORT=8080

EXPOSE 8080

# 容器内以非 root 用户运行。
RUN useradd --create-home --uid 10001 appuser
USER appuser

CMD ["python", "-I", "run.py"]
