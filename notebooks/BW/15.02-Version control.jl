### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 7aa5f11f-984c-44f5-84ae-642e2b53f52e
using Pkg

# ╔═╡ 8304bd08-6e12-4e40-ad9b-eb5c43d49918
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 0a7a3a9f-8c3b-4136-99b0-950adc264647
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 7064d4cf-f11f-4619-a16d-d13595254b52
md" ## Chapter 15.2 - Statistical modeling as software development: version control."

# ╔═╡ cda1160e-b059-4d16-9d12-f9794f0533ee
md" ##### Set page layout for notebook."

# ╔═╡ d84aa4d1-3411-4ba9-8123-69e177899730
notebook_layout()

# ╔═╡ 5da69546-8212-41b7-8c01-bfd470c9459b
md"""
Chapter 15 of the book has no code. Section 15.2 recommends version control (Git) as the first piece of infrastructure in a project: it lets you go back to a version that worked, see exactly what changed between versions, and merge work done separately. Small changes to one model are tracked by version control, but clearly different models go in different files so they are easy to compare, and commit messages keep notes of the findings and decisions of the iterative model building. Version control is not just for code but also for reports, graphs and data, and "release candidate" versions that go with a milestone report or publication get a label (a tag) instead of names like `_final_final_161020.pdf`.

This notebook runs `git` in a temporary folder to show these steps for a Stan program, and how to record which version of the code produced a result. It needs `git` on the path (on macOS it comes with the Xcode command line tools).
"""

# ╔═╡ c62598c7-5e7c-43d3-825c-40932f76789d
git_version = try
	strip(read(`git --version`, String))
catch
	"git not found: install it (xcode-select --install on macOS) to run this notebook"
end

# ╔═╡ ecb74eba-2870-47a6-89d0-0442f5efca47
"""
    git(dir, args...)

Run `git args...` in `dir` and return its output without the final newline.
Commits are made with a fixed author, so the notebook does not depend on
the user's git configuration.
"""
git(dir, args...) = strip(read(`git -C $dir -c user.name=Notebook -c user.email=notebook@example.com $args`, String));

# ╔═╡ e4fe485b-f486-4cb0-a1cd-a79665425d97
md" ### A repository with two versions of a model."

# ╔═╡ 9edc44f3-1cfd-4671-b1d3-58d76f8a476e
md"
Pluto runs cells in the order of their dependencies, not their position, so each step below returns a value (a commit id or a tag) that the next step uses. That keeps the git commands in the right order.
"

# ╔═╡ f28df351-ad74-4f72-98ca-74ac1cdb65f7
stan_normal = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 20);
  sigma ~ exponential(0.5);
  y ~ normal(mu, sigma);
}
";

# ╔═╡ f390f97d-7167-4b83-ab1b-6d615f408e77
stan_student = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
  real<lower=1> nu;
}
model {
  mu ~ normal(0, 20);
  sigma ~ exponential(0.5);
  nu ~ gamma(2, 0.1);
  y ~ student_t(nu, mu, sigma);
}
";

# ╔═╡ 5fc894f2-3c77-46a9-9ba8-e8379db40e34
repo = let dir = mktempdir()
	git(dir, "init", "-q", "-b", "main")
	dir
end

# ╔═╡ a00ca121-82ff-428a-b5d1-0cdda2b6ed18
commit_1 = begin
	write(joinpath(repo, "measurements.stan"), stan_normal)
	git(repo, "add", "measurements.stan")
	git(repo, "commit", "-q", "-m", "Normal model for the measurements")
	git(repo, "rev-parse", "--short", "HEAD")
end

# ╔═╡ 1bc5b7d5-565d-4fd8-a6b9-af8571dd878a
md"
The first report is written from this version, so it gets a tag:
"

# ╔═╡ b347f5ef-3024-4e0d-914a-f62796879e8c
tag_1 = begin
	commit_1
	git(repo, "tag", "-a", "report-1", "-m", "Version used for the first report")
	"report-1"
end

# ╔═╡ 3b494a4e-76da-4af4-88bf-14f7d57d7ce5
md"
A posterior predictive check then shows a few measurements far from the rest, and the model is changed to a Student-``t``. The commit message says why:
"

# ╔═╡ f314a78c-fb27-4f24-a653-aceacf471782
commit_2 = begin
	tag_1
	write(joinpath(repo, "measurements.stan"), stan_student)
	git(repo, "commit", "-q", "-a", "-m",
		"Student-t measurement model: predictive checks showed 3 outliers the normal model cannot produce")
	git(repo, "rev-parse", "--short", "HEAD")
end

# ╔═╡ 930e2b36-e90a-4e8b-bdc0-36933929c16e
Base.Text(git(repo, "log", "--oneline", "--decorate", commit_2))

# ╔═╡ 39b059ed-44cb-4683-8824-0a1cc0ca6f6f
md"
What changed since the report, line by line:
"

# ╔═╡ 2a9b6940-2614-4107-95e1-3f8a402bca0d
Base.Text(git(repo, "diff", tag_1, commit_2, "--", "measurements.stan"))

# ╔═╡ 85309145-9677-4a29-939c-e101cbd24713
md" ### Going back to an earlier version."

# ╔═╡ a1bfaef2-a2ba-4b8c-b80a-bc59b7b25f49
md"
The program behind the first report can be recovered from the tag at any time, without keeping a copy around:
"

# ╔═╡ fa24aafe-884a-445c-be16-264ccc255f5b
src_report_1 = (commit_2; git(repo, "show", "$(tag_1):measurements.stan"))

# ╔═╡ 4bd64ed8-9850-4263-a3c8-ccfcf50b3265
strip(src_report_1) == strip(stan_normal)

# ╔═╡ ae207ae0-4167-4c31-a47e-543e6ab0baed
md"
Both versions are fitted to the same data, and each result carries the commit it came from. Three of the 40 measurements are outliers:
"

# ╔═╡ 9fefddf9-f7ea-48e3-a55d-ec4a0d5fa5d9
begin
	y_meas = 10 .+ randn(Xoshiro(1521), 40)
	y_meas[1:3] .= [25.0, -8.0, 30.0]
	versions = [("report-1", git(repo, "rev-parse", "--short", "$(tag_1)^{commit}"), src_report_1),
		("main", commit_2, git(repo, "show", "$(commit_2):measurements.stan"))]
	DataFrame(map(enumerate(versions)) do (i, (label, commit, src))
		fit = stan(StanModel("version_control_1502_$i", src), Sample(); data = (N = 40, y = y_meas), seed = 1)
		post = posterior_df(fit)
		(version = label, commit = commit, mean_mu = mean(post.mu), sd_mu = std(post.mu), mean_sigma = mean(post.sigma))
	end)
end

# ╔═╡ d06ab501-ef48-45c8-a553-96bb09454cb2
md"
The normal model is pulled toward the outliers and has a larger ``\sigma``; the Student-``t`` model gives a location near 10, where the data were simulated. With the commit id next to each result, there is no question which program produced which number.
"

# ╔═╡ 5346a940-0f4f-4e2e-ab8d-71e9a4c1c226
md" ### This project under version control."

# ╔═╡ 6cc76512-1d8b-40f9-9e54-8e3ccb26585e
md"
The notebooks and the support package are each a Git repository. A result is only traceable to a commit if the files had no uncommitted changes when it was made, so a provenance record contains both the commit and whether the working tree was clean:
"

# ╔═╡ db0a75eb-2c81-46aa-bb41-4f3065098ba0
"""
    provenance(dir)

The current commit of the git repository at `dir` and whether it has
uncommitted changes (`dirty`), or `nothing` if `dir` is not a repository.
"""
function provenance(dir)
	isdir(joinpath(dir, ".git")) || return nothing
	(commit = git(dir, "rev-parse", "--short", "HEAD"),
	 dirty = !isempty(git(dir, "status", "--porcelain")))
end;

# ╔═╡ 8c82e882-d35c-4e74-b857-30b7758f65a5
DataFrame(map(["BayesianWorkflowCmdStanPluto", "BayesianWorkflowCmdStanPlutoSupport"]) do name
	p = provenance(expanduser("~/.julia/dev/$name"))
	(repository = name, commit = isnothing(p) ? missing : p.commit, uncommitted_changes = isnothing(p) ? missing : p.dirty)
end)

# ╔═╡ 87bad573-9c83-4000-8d86-9e5409d1ca46
Base.Text(git(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"), "log", "--oneline", "-5"))

# ╔═╡ 089e2454-92ed-4c75-8d84-0f72df349bcc
md"
In this project the Stan programs live as strings inside the notebooks, so a notebook file is the unit that is versioned: each chapter is committed separately, and the data a notebook uses are versioned with the support package (`data/`). The repositories are public on GitHub, so anyone can see which code and data produced a figure. For models that guide policy decisions the book points to a public repository as a way to make clear which model, data, inference settings and scripts were used for a report, with the Imperial College COVID-19 models and scripts (Flaxman et al. 2020) as an example.
"

# ╔═╡ Cell order:
# ╠═7aa5f11f-984c-44f5-84ae-642e2b53f52e
# ╠═8304bd08-6e12-4e40-ad9b-eb5c43d49918
# ╠═0a7a3a9f-8c3b-4136-99b0-950adc264647
# ╟─7064d4cf-f11f-4619-a16d-d13595254b52
# ╟─cda1160e-b059-4d16-9d12-f9794f0533ee
# ╠═d84aa4d1-3411-4ba9-8123-69e177899730
# ╟─5da69546-8212-41b7-8c01-bfd470c9459b
# ╠═c62598c7-5e7c-43d3-825c-40932f76789d
# ╠═ecb74eba-2870-47a6-89d0-0442f5efca47
# ╟─e4fe485b-f486-4cb0-a1cd-a79665425d97
# ╟─9edc44f3-1cfd-4671-b1d3-58d76f8a476e
# ╠═f28df351-ad74-4f72-98ca-74ac1cdb65f7
# ╠═f390f97d-7167-4b83-ab1b-6d615f408e77
# ╠═5fc894f2-3c77-46a9-9ba8-e8379db40e34
# ╠═a00ca121-82ff-428a-b5d1-0cdda2b6ed18
# ╟─1bc5b7d5-565d-4fd8-a6b9-af8571dd878a
# ╠═b347f5ef-3024-4e0d-914a-f62796879e8c
# ╟─3b494a4e-76da-4af4-88bf-14f7d57d7ce5
# ╠═f314a78c-fb27-4f24-a653-aceacf471782
# ╠═930e2b36-e90a-4e8b-bdc0-36933929c16e
# ╟─39b059ed-44cb-4683-8824-0a1cc0ca6f6f
# ╠═2a9b6940-2614-4107-95e1-3f8a402bca0d
# ╟─85309145-9677-4a29-939c-e101cbd24713
# ╟─a1bfaef2-a2ba-4b8c-b80a-bc59b7b25f49
# ╠═fa24aafe-884a-445c-be16-264ccc255f5b
# ╠═4bd64ed8-9850-4263-a3c8-ccfcf50b3265
# ╟─ae207ae0-4167-4c31-a47e-543e6ab0baed
# ╠═9fefddf9-f7ea-48e3-a55d-ec4a0d5fa5d9
# ╟─d06ab501-ef48-45c8-a553-96bb09454cb2
# ╟─5346a940-0f4f-4e2e-ab8d-71e9a4c1c226
# ╟─6cc76512-1d8b-40f9-9e54-8e3ccb26585e
# ╠═db0a75eb-2c81-46aa-bb41-4f3065098ba0
# ╠═8c82e882-d35c-4e74-b857-30b7758f65a5
# ╠═87bad573-9c83-4000-8d86-9e5409d1ca46
# ╟─089e2454-92ed-4c75-8d84-0f72df349bcc
