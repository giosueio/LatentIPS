# Latent Interacting Particle Systems

## SIRS Inference

Train:

```bash
python train.py --experiment sirs_inference --method <METHOD> --device cuda --output-dir outputs
```

Evaluate:

```bash
python eval.py --experiment sirs_inference --method <METHOD> --device cuda --input-dir outputs --output-dir outputs
```

Methods:

- `twistnet_kl`
- `twistnet_dre`
- `tag_dre`
- `nasx`
- `nasmc`
- `bpf`

## SIRS Parameter Learning

Train:

```bash
python train.py --experiment sirs_param --method <METHOD> --device cuda --output-dir outputs
```

Evaluate:

```bash
python eval.py --experiment sirs_param --method <METHOD> --input-dir outputs --output-dir outputs
```

Methods:

- `twistnet_kl`
- `twistnet_dre`
- `tag_dre`
- `nasx`
- `nasmc`
- `bpf`

## Wildfire

Train:

```bash
python train.py --experiment wildfire --method <METHOD> --device cuda --output-dir outputs
```

Evaluate:

```bash
python eval.py --experiment wildfire --method <METHOD> --device cuda --input-dir outputs --output-dir outputs
```

Methods:

- `twistnet_kl`
- `twistnet_dre`
- `nasx`
- `nasmc`