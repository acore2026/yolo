export LD_LIBRARY_PATH="$(python - <<'PY'
import os, site, glob
dirs=set()
for r in site.getsitepackages():
    for d in glob.glob(os.path.join(r, "nvidia", "*", "lib")):
        dirs.add(d)
print(":".join(sorted(dirs)))
PY
)":${LD_LIBRARY_PATH:-}