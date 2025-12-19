//! Actor模式并发架构模块
//!
//! 实现基于Actor模型的并发处理系统，解决线程安全问题
//! 支持真正的并行处理，消除共享状态冲突

pub mod messages;
pub mod resampler_actor;
pub mod batch_manager;
pub mod actor_pool;

// 重新导出主要类型
pub use messages::*;
pub use resampler_actor::{ResamplerActor, ActorHandle, ActorStats};
pub use batch_manager::{BatchActorManager, LoadBalancer, LoadBalancingStrategy, ManagerStats};
pub use actor_pool::{ActorPool, ActorPoolConfig, ActorPoolStats};