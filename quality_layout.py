"""Independent action-quality schema; no policy/configuration imports."""
QUALITY_WIDTH = 16
QUALITY_DIM = 2 * 27 * QUALITY_WIDTH
QUALITY_FIELDS = ('present','move','switch','target_enemy','target_ally','target_self',
                  'physical','special','status','target_hp','actor_hp','harmful_ally',
                  'wasted_heal','doomed_setup','known_failure','switch_utility')
QUALITY_FEATURE_NAMES = QUALITY_FIELDS
QUALITY_INDEX = {name:index for index,name in enumerate(QUALITY_FIELDS)}
QUALITY_PRIOR_WEIGHTS = (0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,-2.,-.8,-.8,-1.5,.2)
QUALITY_PRIOR_LIMIT = 4.0
QUALITY_VERSION = 'decision_quality_v1'
