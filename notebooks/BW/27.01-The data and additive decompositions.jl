### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 071eedb0-7b62-4ffd-9577-38f972765c9a
using Pkg

# ╔═╡ b4c94492-37f7-4a24-b024-c272a03400ad
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ cb3cea66-fd4f-4eef-bb58-33276e5ed255
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 6a16975b-9b45-4145-9db6-acf92517cd24
md" ## Chapter 27.1-27.2 - Model building, time-series decomposition for birthdays: the data and additive decompositions."

# ╔═╡ 7b4d68b4-8c06-46e0-9682-0cd2c907395d
md" ##### Set page layout for notebook."

# ╔═╡ b0270c4e-d113-4e02-96d5-19980269d4b1
notebook_layout()

# ╔═╡ 7fb5d7a7-2906-4218-bbc5-43273cbb1ea0
md"""
The number of births each day in the United States, 1969-1988, shows a long-term trend, an annual cycle and a weekly pattern. Averages by day of week and day of year, and an additive multilevel model on the log scale, give a first decomposition.
"""

# ╔═╡ b9610ac3-3331-47dd-bb9b-6d7d54a710a2
md" ### 27.1 From 30 days to 366."

# ╔═╡ e3a83d59-0772-4f9b-b0ee-fbd31592c151
begin
	births = CSV.read(bw_datadir("birthdays", "births_usa_1969.csv"), DataFrame)
	births.relative = births.births ./ mean(births.births) .* 100     # relative number of births (%)
	births.t = 1969 .+ (births.id .- 0.5) ./ 365.25                   # time in years, for plotting
	y_births = log.(births.relative)
	ysd = std(y_births)
	xsd = std(births.id)
	# floating special days (as in the book's code)
	memorial_days = findall((births.month .== 5) .& (births.day_of_week .== 1) .& (births.day .>= 25))
	labor_days = let d = findall((births.month .== 9) .& (births.day_of_week .== 1) .& (births.day .<= 7)); [d; d .+ 1] end
	thanksgiving_days = let d = findall((births.month .== 11) .& (births.day_of_week .== 4) .& (22 .<= births.day .<= 28)); [d; d .+ 1] end
	(days = nrow(births), years = extrema(births.year), mean_births_per_day = round(mean(births.births)))
end

# ╔═╡ 0f33e870-8cab-42fa-94a1-853231b33c92
begin
	weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
	# day_of_year2: 1 March = 61 every year (day 60 is 29 February)
	month_starts = [1, 32, 61, 92, 122, 153, 183, 214, 245, 275, 306, 336]
	month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
	doy_axis(f; kw...) = Axis(f; xticks = (month_starts, month_names), xlabel = "Day of year", kw...)
	dow_axis(f; kw...) = Axis(f; xticks = (1:7, weekdays), xlabel = "Day of week", kw...)
	special_days = [(1, "New year"), (45, "Valentine's day"), (60, "Leap day"), (92, "April 1st"),
		(186, "Independence day"), (305, "Halloween"), (360, "Christmas")]
	thirteenths = month_starts .+ 12
end;

# ╔═╡ 7a7ed117-1d7c-4c75-8d63-b8d6b105e493
colmeans(post, v, n) = [mean(post[:, "$v.$i"]) for i in 1:n]

# ╔═╡ e17e14fb-79ad-4657-b104-51d2517d64ff
let
	f = Figure(; size = (1000, 350))
	ax = Axis(f[1, 1]; xlabel = "Year", ylabel = "Number of births")
	scatter!(ax, births.t, births.births; color = (:black, 0.4), markersize = 2)
	f
end

# ╔═╡ 33a70e98-c352-43a9-a33b-c1bb35c76d0e
md"
Figure 27.2: births per day. There is a long-term trend, an annual cycle, and two clusters (weekdays and weekends).
"

# ╔═╡ fb437f95-de02-4751-bba1-0f76eaf66873
md" ### 27.2 Additive decompositions."

# ╔═╡ 074eba44-2297-439e-86ee-d73c1ea828f2
function averages!(f, d; label = nothing, color = :black)
	a = combine(groupby(d, :day_of_week), :relative => mean => :m)
	b = combine(groupby(d, :day_of_year2), :relative => mean => :m)
	scatterlines!(f.content[1], a.day_of_week, a.m ./ 100; color, label)
	lines!(f.content[2], b.day_of_year2, b.m ./ 100; color, label)
	f
end

# ╔═╡ 83a93900-e4d3-4a4d-9f8e-3836a884109a
let
	f = Figure(; size = (1000, 350))
	dow_axis(f[1, 1]; title = "Days of week", ylabel = "Relative number of births", limits = (nothing, (0.8, 1.15)))
	doy_axis(f[1, 2]; title = "Days of year", ylabel = "Relative number of births", limits = (nothing, (0.8, 1.15)))
	averages!(f, births)
	colsize!(f.layout, 1, Relative(0.3))
	f
end

# ╔═╡ 4eff5992-a40c-4417-b1c8-50d511b7ed13
md"
Figure 27.3: average births by day of week and day of year, relative to the overall average.
"

# ╔═╡ 22fc7cfe-7ff6-4047-9e5c-2217730327e8
let
	f = Figure(; size = (1000, 350))
	dow_axis(f[1, 1]; title = "Days of week", ylabel = "Relative number of births", limits = (nothing, (0.8, 1.15)))
	doy_axis(f[1, 2]; title = "Days of year", ylabel = "Relative number of births", limits = (nothing, (0.8, 1.15)))
	averages!(f, filter(r -> r.year <= 1978, births); label = "1969-1978", color = :steelblue)
	averages!(f, filter(r -> r.year > 1978, births); label = "1979-1988", color = :red)
	axislegend(f.content[1]; position = :lb)
	colsize!(f.layout, 1, Relative(0.3))
	f
end

# ╔═╡ 96be4cc1-2ab2-4469-aebc-4a25d6467ae3
md"
Figure 27.4: the same averages for the two decades. The variation is larger in the second decade, when induced and cesarean births were more common.
"

# ╔═╡ 4bcfdb9e-a18c-4b2d-a23e-5b1c077edb65
md"
#### An additive model on the log scale.

The book fits `stan_glmer(log(births) ~ (1 | day_of_year) + (1 | day_of_week) + (1 | year))`, which is not in the book's code. Here it is written in Stan, with sum-to-zero group effects: with an unconstrained intercept and three sets of varying intercepts, the 4 chains mixed very poorly (``\hat{R}`` 1.5, 376 s), as in Section 12.3.
"

# ╔═╡ 080ede06-1ad6-4ff8-bded-8f7b12001d1f
stan_additive = "
// log(births) ~ (1 | day_of_year) + (1 | day_of_week) + (1 | year), as stan_glmer in the book,
// with sum-to-zero group effects so that the intercept is identified
data {
  int<lower=1> N;
  vector[N] y;                                  // log births
  array[N] int<lower=1, upper=366> day_of_year;
  array[N] int<lower=1, upper=7> day_of_week;
  int<lower=1> Y;
  array[N] int<lower=1, upper=Y> year;
}
parameters {
  real alpha;
  sum_to_zero_vector[366] a_doy;
  sum_to_zero_vector[7] a_dow;
  sum_to_zero_vector[Y] a_year;
  real<lower=0> sigma_doy;
  real<lower=0> sigma_dow;
  real<lower=0> sigma_year;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(mean(y), 2.5);
  a_doy ~ normal(0, sigma_doy);
  a_dow ~ normal(0, sigma_dow);
  a_year ~ normal(0, sigma_year);
  sigma_doy ~ exponential(1);
  sigma_dow ~ exponential(1);
  sigma_year ~ exponential(1);
  sigma ~ exponential(1);
  y ~ normal(alpha + a_doy[day_of_year] + a_dow[day_of_week] + a_year[year], sigma);
}
";

# ╔═╡ 974fca5b-4c00-4531-9096-83227e33833b
begin
	m_add = StanModel("births_additive", stan_additive)
	additive_data(r) = (N = length(r), y = log.(births.births[r]), day_of_year = births.day_of_year2[r],
		day_of_week = births.day_of_week[r], Y = length(unique(births.year[r])), year = births.year[r] .- minimum(births.year[r]) .+ 1)
	fit_add = stan(m_add, Sample(); data = additive_data(1:nrow(births)), seed = 1)
	filter(r -> startswith(r.name, "sigma") || r.name == "alpha", fit_summary(fit_add))[:, [:name, :Mean, :StdDev, :R_hat, :ESS_bulk]]
end

# ╔═╡ b4d325c7-e648-4209-b5bd-8e652be3cf1a
function effects!(f, fit, years; color = :black, label = nothing)
	p = posterior_df(fit)
	scatterlines!(f.content[1], years, exp.(colmeans(p, "a_year", length(years))); color, label)
	scatterlines!(f.content[2], 1:7, exp.(colmeans(p, "a_dow", 7)); color, label)
	lines!(f.content[3], 1:366, exp.(colmeans(p, "a_doy", 366)); color, label)
	f
end

# ╔═╡ bc2dcd7d-9e1c-4334-88bc-9b59e93cc7ea
function effects_figure()
	f = Figure(; size = (1000, 330))
	Axis(f[1, 1]; title = "Year effects", xlabel = "Year", ylabel = "Coefficient", limits = (nothing, (0.8, 1.15)))
	dow_axis(f[1, 2]; title = "Day of week effects", limits = (nothing, (0.8, 1.15)))
	doy_axis(f[1, 3]; title = "Day of year effects", limits = (nothing, (0.8, 1.15)))
	colsize!(f.layout, 3, Relative(0.45))
	f
end

# ╔═╡ ebdb3115-8a71-4b30-8ae7-e57c88c2cb43
effects!(effects_figure(), fit_add, 1969:1988)

# ╔═╡ b62ad282-c441-43e8-93c8-be30aa206287
md"
Figure 27.5: the multiplicative effects ``\exp(a)`` at the posterior means. The day-of-year effects are cleaner than the raw averages of Figure 27.3, because the day-of-week effects are accounted for.
"

# ╔═╡ 6e2f8f0d-0a45-47e4-b192-7458ac977900
begin
	first_half, second_half = findall(<=(1978), births.year), findall(>(1978), births.year)
	fit_add_1 = stan(m_add, Sample(); data = additive_data(first_half), seed = 1)
	fit_add_2 = stan(m_add, Sample(); data = additive_data(second_half), seed = 1)
	let f = effects_figure()
		effects!(f, fit_add_1, 1969:1978; color = :steelblue, label = "1969-1978")
		effects!(f, fit_add_2, 1979:1988; color = :red, label = "1979-1988")
		axislegend(f.content[2]; position = :lb)
		f
	end
end

# ╔═╡ a94e8321-8d6f-4412-814f-40815749b99e
md"
Figure 27.6: the additive model fitted to each decade. The year effects are relative to the mean of each half, so they jump at the midpoint. The day-of-week and day-of-year effects are larger in the second decade.
"

# ╔═╡ Cell order:
# ╠═071eedb0-7b62-4ffd-9577-38f972765c9a
# ╠═b4c94492-37f7-4a24-b024-c272a03400ad
# ╠═cb3cea66-fd4f-4eef-bb58-33276e5ed255
# ╟─6a16975b-9b45-4145-9db6-acf92517cd24
# ╟─7b4d68b4-8c06-46e0-9682-0cd2c907395d
# ╠═b0270c4e-d113-4e02-96d5-19980269d4b1
# ╟─7fb5d7a7-2906-4218-bbc5-43273cbb1ea0
# ╟─b9610ac3-3331-47dd-bb9b-6d7d54a710a2
# ╠═e3a83d59-0772-4f9b-b0ee-fbd31592c151
# ╠═0f33e870-8cab-42fa-94a1-853231b33c92
# ╠═7a7ed117-1d7c-4c75-8d63-b8d6b105e493
# ╠═e17e14fb-79ad-4657-b104-51d2517d64ff
# ╟─33a70e98-c352-43a9-a33b-c1bb35c76d0e
# ╟─fb437f95-de02-4751-bba1-0f76eaf66873
# ╠═074eba44-2297-439e-86ee-d73c1ea828f2
# ╠═83a93900-e4d3-4a4d-9f8e-3836a884109a
# ╟─4eff5992-a40c-4417-b1c8-50d511b7ed13
# ╠═22fc7cfe-7ff6-4047-9e5c-2217730327e8
# ╟─96be4cc1-2ab2-4469-aebc-4a25d6467ae3
# ╟─4bcfdb9e-a18c-4b2d-a23e-5b1c077edb65
# ╠═080ede06-1ad6-4ff8-bded-8f7b12001d1f
# ╠═974fca5b-4c00-4531-9096-83227e33833b
# ╠═b4d325c7-e648-4209-b5bd-8e652be3cf1a
# ╠═bc2dcd7d-9e1c-4334-88bc-9b59e93cc7ea
# ╠═ebdb3115-8a71-4b30-8ae7-e57c88c2cb43
# ╟─b62ad282-c441-43e8-93c8-be30aa206287
# ╠═6e2f8f0d-0a45-47e4-b192-7458ac977900
# ╟─a94e8321-8d6f-4412-814f-40815749b99e
