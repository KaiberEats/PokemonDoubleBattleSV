"""Warm-start the evaluated best model with conservative loss/curriculum refinements.

Uses the existing MaxDamage trainer, rewards, checkpoint protection and frozen
validation. No observation expansion, opponent changes or extra move bans.
"""
import asyncio
import train_latest as shared

DEFAULT_LOAD_MODEL="models/latest_20261217_061348.pt"
DEFAULT_SAVE_MODEL="models/refined.pt"


def build_parser():
    parser=shared.build_parser()
    parser.description=__doc__
    parser.set_defaults(load_model=DEFAULT_LOAD_MODEL,save_model=DEFAULT_SAVE_MODEL,
        battles=10000,round_battles=2000,eval_per_matchup=30,confirm_per_matchup=40,
        seed=43,lr=5e-5,damage_rank_coef=.05,preview_entropy_coef=.03,
        quality_loss_coef=.2,focus_matchups=7,record_decisions=True)
    parser.add_argument('--no-decision-trace',dest='record_decisions',action='store_false')
    return parser


async def main(**kwargs):
    options=vars(build_parser().parse_args([]))
    options.update(kwargs)
    return await shared.main(**options,trainer_name='train_refined')


if __name__=='__main__':
    parser=build_parser();args=parser.parse_args()
    try:shared._validate_options(vars(args))
    except ValueError as error:parser.error(str(error))
    asyncio.run(main(**vars(args)))
