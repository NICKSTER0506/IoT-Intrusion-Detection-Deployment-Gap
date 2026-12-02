FROM debian:bookworm-slim
RUN apt-get update -qq && apt-get install -y -qq python3 hping3 nmap curl iputils-ping && rm -rf /var/lib/apt>
WORKDIR /app
COPY traffic_api.py .
CMD ["python3", "traffic_api.py"]
