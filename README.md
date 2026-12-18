# jasp-anova

Bayesian Repeated Measures ANOVA module for NEO JASP (Python SDK + jasp-graphs + jaspbayes-rs).

Built on [`RensDofferhoff/jasp-sdk`](https://github.com/RensDofferhoff/jasp-sdk) + [`RensDofferhoff/jasp-graphs`](https://github.com/RensDofferhoff/jasp-graphs) + [`jasp-stats/jaspBayesCore`](https://github.com/jasp-stats/jaspBayesCore).

## Analyses Included
- `Anova`
- `Ancova`
- `AnovaRepeatedMeasures`
- `Manova`
- `AnovaBayesian`
- `AnovaRepeatedMeasuresBayesian`
- `AncovaBayesian`

## Installation & Testing

```bash
uv pip install git+https://github.com/RensDofferhoff/jasp-sdk.git
uv pip install git+https://github.com/RensDofferhoff/jasp-graphs.git
uv pip install git+https://github.com/RensDofferhoff/jasp-anova.git

# Run module test suite
pytest tests
```
