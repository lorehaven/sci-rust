# Sourced (`. scripts/ci-pyenv.sh`), not run: puts the virtual environment that scripts/ci-pip.sh makes for a step first on
# PATH, if there is one. The image itself carries no NumPy or SciPy; what a step needs is installed for that step only.
if [ -x "$PWD/target/ci/venv/bin/python3" ]; then
  PATH="$PWD/target/ci/venv/bin:$PATH"
  export PATH
fi
