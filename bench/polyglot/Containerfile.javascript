# Sandbox for the polyglot exercises (javascript): jest and babel installed once at build time (network), into
# /opt/node_modules; every exercise shares the same dev dependencies. Exercises are mounted at run time, no network then.
FROM docker.io/library/node:22-slim@sha256:be979e5523c76fa4d5ca4ebd3099078f220aa47ec39c48ad5b5df9314debd6eb
WORKDIR /opt
COPY package.json /opt/package.json
RUN npm install --no-audit --no-fund
