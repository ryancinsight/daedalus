//! Independent quadratics and explicit search-exhaustion contracts.
use daedalus::{
    ObjectiveError,
    wolfe::{LbfgsConfig, LbfgsTermination, Outcome, Search, SearchOptions, minimize},
};

fn options(search: Search) -> SearchOptions<f64> {
    SearchOptions {
        search,
        max_trials: 20,
        initial_step: 1.,
        relative_gradient: false,
    }
}

#[test]
fn joint_evaluator_handles_both_search_policies() {
    for search in [Search::Armijo, Search::StrongWolfe] {
        let mut calls = 0;
        let result = minimize(
            &[3., -5.],
            &LbfgsConfig::default(),
            &options(search),
            |x, g| {
                calls += 1;
                g[0] = x[0] - 1.;
                g[1] = 8. * (x[1] + 2.);
                Ok(f64::midpoint(g[0] * g[0], g[1] * g[1] / 8.))
            },
        )
        .expect("valid");
        let Outcome::Finished(r) = result else {
            panic!("search stalled")
        };
        assert!(r.termination.is_converged() && r.cost < 1e-12 && calls > r.iterations);
        assert!(
            (r.gradient_norm
                - (r.parameters[0] - 1.)
                    .abs()
                    .max(8. * (r.parameters[1] + 2.).abs()))
            .abs()
                < 1e-14
        );
    }
}

#[test]
fn bounded_domain_and_fatal_errors_are_distinct() {
    let mut calls = 0;
    let opts = SearchOptions {
        max_trials: 3,
        ..options(Search::StrongWolfe)
    };
    let result = minimize(&[1.], &LbfgsConfig::default(), &opts, |x, g| {
        calls += 1;
        if x[0] < 1. {
            return Err(ObjectiveError::Domain {
                reason: "outside support".into(),
            });
        }
        g[0] = 1.;
        Ok(0.5)
    })
    .expect("domain trials recover");
    assert_eq!(calls, 4);
    assert!(matches!(result,Outcome::Stalled{iterations:0,parameters,..} if parameters==[1.]));
    let mut calls = 0;
    assert!(
        minimize(&[1.], &LbfgsConfig::default(), &opts, |_, g| {
            calls += 1;
            g[0] = 1.;
            if calls > 1 {
                return Err(ObjectiveError::Evaluation {
                    reason: "fatal".into(),
                });
            }
            Ok(0.5)
        })
        .is_err()
    );
    assert_eq!(calls, 2);
}

#[test]
fn zero_history_retains_steepest_descent_and_relative_test_uses_norm_ratio() {
    let c = LbfgsConfig {
        history_size: 0,
        max_iterations: 2,
        ..Default::default()
    };
    let opts = SearchOptions {
        initial_step: 0.25,
        ..options(Search::Armijo)
    };
    let Outcome::Finished(r) = minimize(&[2.], &c, &opts, |x, g| {
        g[0] = 2. * x[0];
        Ok(x[0] * x[0])
    })
    .expect("valid") else {
        panic!()
    };
    assert_eq!(r.parameters, [0.5]);
    let c = LbfgsConfig {
        gradient_tolerance: 0.02,
        ..c
    };
    let opts = SearchOptions {
        relative_gradient: true,
        ..opts
    };
    let Outcome::Finished(r) = minimize(&[100.], &c, &opts, |x, g| {
        g[0] = 1.;
        Ok(x[0])
    })
    .expect("valid") else {
        panic!()
    };
    assert_eq!(r.termination, LbfgsTermination::GradientTolerance);
    assert_eq!(r.iterations, 0);
}

#[test]
fn strict_wolfe_never_accepts_armijo_alone() {
    let opts = SearchOptions {
        max_trials: 2,
        ..options(Search::StrongWolfe)
    };
    let r = minimize(&[1.], &LbfgsConfig::default(), &opts, |x, g| {
        g[0] = 1.;
        Ok(x[0])
    })
    .expect("valid");
    assert!(matches!(r, Outcome::Stalled { iterations: 0, .. }));
    let bad = LbfgsConfig {
        history_size: usize::MAX,
        ..Default::default()
    };
    assert!(minimize(&[1.], &bad, &opts, |_, _| panic!()).is_err());
}

#[test]
fn zero_budget_evaluates_once_and_skips_workspace() {
    let mut calls = 0;
    let cfg = LbfgsConfig {
        max_iterations: 0,
        history_size: 32,
        ..Default::default()
    };
    let Outcome::Finished(r) = minimize(&[2.], &cfg, &options(Search::Armijo), |x, g| {
        calls += 1;
        g[0] = x[0];
        Ok(x[0] * x[0] / 2.)
    })
    .expect("valid") else {
        panic!()
    };
    assert_eq!(calls, 1);
    assert_eq!(r.iterations, 0);
    assert_eq!(r.termination, LbfgsTermination::IterationLimit);
    assert_eq!(r.parameters, [2.]);
    assert!((r.gradient_norm - 2.).abs() < f64::EPSILON);
}
