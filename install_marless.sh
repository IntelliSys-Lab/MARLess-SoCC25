docker build -t marless:latest .
docker run -it --rm   -p 6379:6379 -p 8265:8265   marless:latest
