
### Tag version notes

1. git commit -m "Tag vX.Y.Z: changes"
2. git tag vX.Y.Z
3. git push origin main --tags

### Cloning the repository

```
# Cd to where you would like to clone to
$ git clone https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowCmdStanPluto.jl.git BayesianWorkflowCmdStanPluto
$ cd BayesianWorkflowCmdStanPluto/notebooks
$ julia
```
and in the Julia REPL:

```
julia> using Pluto
julia> Pluto.run()
julia>
```

Pluto opens a notebook in your default browser.

### Extract .jl from Jupyter notebook (`jupytext` needs to be installed)

# jupytext --to jl "./ch7.ipynb"
