FROM python:3.11-slim
RUN apt-get update -qq && apt-get install -y -qq gocryptfs fuse3 >/dev/null
