import argparse

EXPERIMENTS = {
    'sine_bc':            'Sine BC Helmholtz: u_xx+u_yy+k²u=0, u(x,1)=sin(2πx)',
    'sinsin_source':      'Sin-Sin source: u_xx+u_yy+k²u=k²sin(kx)sin(ky)',
    'gaussian_1d':        '1D Gaussian source: u_xx+k²u=-A·exp(-(x-0.5)²/σ)',
    'gaussian_2d':        '2D Gaussian source: u_xx+u_yy+k²u=-A·exp(-r²/σ)',
    'gaussian_complex':   'Complex Helmholtz with Gaussian source (real+imag parts)',
    'adaptive_moving_avg':'Adaptive λ via moving average of gradient ratio',
    'adaptive_gradient':  'Adaptive λ via gradient ascent/descent with exp mask',
    'binet':              'BINet: Boundary Integral Network approach',
}


def main():
    parser = argparse.ArgumentParser(
        description='PINN experiments for the Helmholtz equation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Available experiments:\n' + '\n'.join(f'  {k:<22} {v}' for k, v in EXPERIMENTS.items()),
    )
    parser.add_argument(
        '--experiment', '-e',
        type=str,
        required=True,
        choices=list(EXPERIMENTS.keys()),
        metavar='EXPERIMENT',
        help='Name of the experiment to run (see list below)',
    )
    args = parser.parse_args()

    if args.experiment == 'sine_bc':
        from experiments.sine_bc import run
    elif args.experiment == 'sinsin_source':
        from experiments.sinsin_source import run
    elif args.experiment == 'gaussian_1d':
        from experiments.gaussian_1d import run
    elif args.experiment == 'gaussian_2d':
        from experiments.gaussian_2d import run
    elif args.experiment == 'gaussian_complex':
        from experiments.gaussian_complex import run
    elif args.experiment == 'adaptive_moving_avg':
        from experiments.adaptive_moving_avg import run
    elif args.experiment == 'adaptive_gradient':
        from experiments.adaptive_gradient import run
    elif args.experiment == 'binet':
        from experiments.binet import run

    print(f"\nRunning experiment: {args.experiment}")
    print(f"Description: {EXPERIMENTS[args.experiment]}\n")
    run()


if __name__ == '__main__':
    main()
