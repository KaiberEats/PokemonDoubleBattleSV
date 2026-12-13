"""Fork action_tactics and train role, switching, history and outcome features."""
import asyncio

import train_selection_reward as selection_runner

DEFAULT_LOAD_MODEL = "models/action_tactics.pt"
DEFAULT_SAVE_MODEL = "models/strategy.pt"


async def main(parallel_battles=20, battles=5000, *, load_model=DEFAULT_LOAD_MODEL,
               save_model=DEFAULT_SAVE_MODEL, checkpoint_every=1000, seed=42,
               action_tactics_strength=1.0, history_strength=1.0, strategy_strength=1.0,
               auxiliary_coef=.05, failure_reserve=.05, selection_coefficients=None):
    """Retain original MaxDamage and bounded rewards; protect the source model."""
    coefficient_options = {} if selection_coefficients is None else dict(selection_coefficients=selection_coefficients)
    return await selection_runner.main(
        parallel_battles=parallel_battles, battles=battles,
        load_model=load_model, save_model=save_model,
        checkpoint_every=checkpoint_every, seed=seed,
        action_tactics_strength=action_tactics_strength,
        history_strength=history_strength, strategy_strength=strategy_strength,
        auxiliary_coef=auxiliary_coef, failure_reserve=failure_reserve,
        trainer_name="train_strategy", **coefficient_options)


def build_parser():
    parser = selection_runner.build_parser(include_strategy=True)
    parser.description = __doc__
    parser.set_defaults(load_model=DEFAULT_LOAD_MODEL, save_model=DEFAULT_SAVE_MODEL,
                        failure_reserve=.05)
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    if args.parallel_battles < 1 or args.battles < 1 or args.checkpoint_every < 0:
        parser.error("battle counts must be positive; checkpoint-every must be nonnegative")
    asyncio.run(main(**vars(args)))
