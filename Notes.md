
### Tag version notes

1. git commit -m "Tag vX.Y.Z: changes"
2. git tag vX.Y.Z
3. git push origin main --tags

### Cloning the repository

See "Usage" in README.md: clone this project and BayesianWorkflowCmdStanPlutoSupport.jl side by side
in `~/.julia/dev` (Project.toml finds the support package there), instantiate, and start Pluto
from the `notebooks` folder.

### Extract .jl from Jupyter notebook (`jupytext` needs to be installed)

# jupytext --to jl "./ch7.ipynb"
